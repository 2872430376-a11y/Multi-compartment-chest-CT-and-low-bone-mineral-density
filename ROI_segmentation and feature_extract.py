import os
import sys
import time
import subprocess

# 在导入 torch 前配置 CUDA 显存碎片整理策略，适配 8GB 显存连续批量推理
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc
import glob
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from totalsegmentator.python_api import totalsegmentator
from totalsegmentator.map_to_binary import class_map

# 严格对应 2 个表格中的 17 个目标 ROI 文件名
TARGET_17_ROIS = (
    [f"vertebrae_T{i}_trabecular" for i in range(1, 13)]
    + [
        "thoracic_erector_spinae_left",
        "thoracic_erector_spinae_right",
        "thoracic_erector_spinae_bilateral",
        "thoracic_total_perivertebral_muscle",
        "thoracic_perivertebral_soft_tissue",
    ]
)


def get_gpu_memory_status(gpu_id=0):
    """获取当前 GPU 的真实物理显存占用、PyTorch 峰值显存及核心利用率"""
    if not torch.cuda.is_available():
        return "CPU 模式（未使用 GPU）"

    peak_alloc_mb = torch.cuda.max_memory_allocated(gpu_id) / (1024 ** 2)
    reserved_mb = torch.cuda.memory_reserved(gpu_id) / (1024 ** 2)

    free_bytes, total_bytes = torch.cuda.mem_get_info(gpu_id)
    total_mb = total_bytes / (1024 ** 2)
    real_used_mb = (total_bytes - free_bytes) / (1024 ** 2)
    used_pct = 100.0 * real_used_mb / total_mb

    gpu_util_str = ""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_id}",
                "--query-gpu=utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            encoding="utf-8",
            timeout=2,
        ).strip()
        util_pct, temp_c = [x.strip() for x in out.split(",")]
        gpu_util_str = f" | 核心负载: {util_pct}% | 温度: {temp_c}°C"
    except Exception:
        pass

    return (
        f"显卡总显存占用: {real_used_mb:.0f}/{total_mb:.0f} MB ({used_pct:.1f}%) "
        f"| PyTorch峰值: {peak_alloc_mb:.0f} MB (缓存: {reserved_mb:.0f} MB){gpu_util_str}"
    )


def setup_cuda_environment(gpu_id=0):
    """初始化并校验 NVIDIA CUDA GPU 运行环境"""
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        torch.backends.cudnn.benchmark = True
        props = torch.cuda.get_device_properties(gpu_id)
        vram_gb = props.total_memory / (1024 ** 3)
        cuda_ver = torch.version.cuda or "Unknown"
        info = f"GPU:{gpu_id} ({props.name}, {vram_gb:.1f} GB VRAM, CUDA {cuda_ver})"
        return f"gpu:{gpu_id}", info
    else:
        info = "CPU (未检测到可用 CUDA，请确认已安装 CUDA 版 PyTorch)"
        return "cpu", info


def save_binary_mask(mask_bool, ref_nib, out_path):
    """将单个二值掩膜保存为独立的 .nii.gz 文件"""
    mask_nib = nib.Nifti1Image(
        mask_bool.astype(np.uint8),
        affine=ref_nib.affine,
        header=ref_nib.header,
    )
    mask_nib.set_data_dtype(np.uint8)
    nib.save(mask_nib, out_path)


def get_si_axis(affine):
    """根据 NIfTI affine 矩阵动态获取头脚方向（Superior/Inferior）对应的数组轴索引"""
    axcodes = nib.aff2axcodes(affine)
    for idx, code in enumerate(axcodes):
        if code in ("S", "I"):
            return idx
    raise ValueError(f"无法从 affine 方向编码 {axcodes} 中识别头脚轴 (S/I)。")


def get_padded_bbox(mask_bool, zooms, pad_mm):
    """获取布尔掩膜的最小外接边界框，并向外扩展指定的物理距离 (pad_mm)"""
    coords = np.argwhere(mask_bool)
    if coords.size == 0:
        return None

    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    pad_voxels = np.ceil(pad_mm / np.asarray(zooms)).astype(int) + 2

    slices = []
    for dim in range(3):
        start = max(0, int(mins[dim] - pad_voxels[dim]))
        stop = min(mask_bool.shape[dim], int(maxs[dim] + pad_voxels[dim]))
        slices.append(slice(start, stop))
    return tuple(slices)


def is_case_completed(case_out_dir):
    """检查该病例是否已完整生成全部 17 个 ROI 掩膜"""
    if not os.path.isdir(case_out_dir):
        return False
    return all(
        os.path.exists(os.path.join(case_out_dir, f"{roi_name}.nii.gz"))
        for roi_name in TARGET_17_ROIS
    )


def generate_and_save_17_rois(
    ct_path,
    seg_path,
    case_out_dir,
    thoracic_rois,
    erosion_mm=2.0,
    bone_max_hu=600.0,
    muscle_hu_range=(-29.0, 150.0),
    soft_expand_mm=10.0,
    soft_hu_range=(-190.0, 150.0),
):
    """仅生成并保存 17 个目标 ROI 的 3D 二值掩膜 (.nii.gz)"""
    os.makedirs(case_out_dir, exist_ok=True)

    ct_nib = nib.load(ct_path)
    seg_nib = nib.load(seg_path)

    if ct_nib.shape[:3] != seg_nib.shape[:3]:
        raise ValueError(
            f"CT 尺寸 {ct_nib.shape[:3]} 与分割掩膜尺寸 {seg_nib.shape[:3]} 不匹配！"
        )

    ct_data = ct_nib.get_fdata(dtype=np.float32)
    seg_data = np.asarray(seg_nib.dataobj, dtype=np.int16)

    zooms = tuple(float(z) for z in seg_nib.header.get_zooms()[:3])
    si_axis = get_si_axis(seg_nib.affine)
    other_axes = tuple(i for i in range(3) if i != si_axis)

    name_to_id = {name: idx for idx, name in class_map["total"].items()}
    thoracic_raw_union = np.zeros_like(seg_data, dtype=bool)

    # 1. 生成并保存 T1-T12 3D 骨松质 (12 个 ROI)
    for roi_name in thoracic_rois:
        roi_id = name_to_id.get(roi_name)
        roi_mask = (
            (seg_data == roi_id)
            if roi_id is not None
            else np.zeros_like(seg_data, dtype=bool)
        )
        trab_mask = np.zeros_like(seg_data, dtype=bool)

        if np.any(roi_mask):
            thoracic_raw_union |= roi_mask
            bbox = get_padded_bbox(roi_mask, zooms, pad_mm=erosion_mm)
            sub_roi = roi_mask[bbox]
            sub_ct = ct_data[bbox]

            dist_map = distance_transform_edt(sub_roi, sampling=zooms)
            sub_trab = dist_map >= erosion_mm
            if bone_max_hu is not None:
                sub_trab &= sub_ct <= bone_max_hu

            trab_mask[bbox] = sub_trab

        out_roi_key = f"{roi_name}_trabecular"
        save_binary_mask(
            trab_mask, seg_nib, os.path.join(case_out_dir, f"{out_roi_key}.nii.gz")
        )

    # 2. 动态确定 T1-T12 头脚方向范围
    thoracic_si_mask = np.zeros_like(seg_data, dtype=bool)
    if np.any(thoracic_raw_union):
        si_indices = np.where(thoracic_raw_union.any(axis=other_axes))[0]
        si_min, si_max = int(si_indices[0]), int(si_indices[-1])

        si_slices = [slice(None)] * 3
        si_slices[si_axis] = slice(si_min, si_max + 1)
        thoracic_si_mask[tuple(si_slices)] = True

    # 3. 生成并保存胸段竖脊肌左右侧、双侧合并及椎旁总肌肉 (4 个 ROI)
    muscle_specs = [
        ("autochthon_left", "thoracic_erector_spinae_left"),
        ("autochthon_right", "thoracic_erector_spinae_right"),
    ]

    individual_muscle_masks = {}
    all_perivertebral_muscle_raw = np.zeros_like(seg_data, dtype=bool)

    for ts_name, out_name in muscle_specs:
        ts_id = name_to_id.get(ts_name)
        if ts_id is not None:
            m_mask = (seg_data == ts_id) & thoracic_si_mask & (~thoracic_raw_union)
        else:
            m_mask = np.zeros_like(seg_data, dtype=bool)

        individual_muscle_masks[out_name] = m_mask
        all_perivertebral_muscle_raw |= m_mask
        save_binary_mask(
            m_mask, seg_nib, os.path.join(case_out_dir, f"{out_name}.nii.gz")
        )

    left_es = individual_muscle_masks["thoracic_erector_spinae_left"]
    right_es = individual_muscle_masks["thoracic_erector_spinae_right"]
    erector_bilateral = left_es | right_es
    save_binary_mask(
        erector_bilateral,
        seg_nib,
        os.path.join(case_out_dir, "thoracic_erector_spinae_bilateral.nii.gz"),
    )

    total_muscle_clean = (
        all_perivertebral_muscle_raw
        & (ct_data >= muscle_hu_range[0])
        & (ct_data <= muscle_hu_range[1])
    )
    save_binary_mask(
        total_muscle_clean,
        seg_nib,
        os.path.join(case_out_dir, "thoracic_total_perivertebral_muscle.nii.gz"),
    )

    # 4. 生成并保存胸椎周围其余 3D 软组织壳层 (1 个 ROI)
    soft_tissue_shell = np.zeros_like(seg_data, dtype=bool)
    if np.any(thoracic_raw_union):
        bbox_shell = get_padded_bbox(thoracic_raw_union, zooms, pad_mm=soft_expand_mm)
        sub_union = thoracic_raw_union[bbox_shell]
        sub_ct = ct_data[bbox_shell]
        sub_si = thoracic_si_mask[bbox_shell]
        sub_muscles = all_perivertebral_muscle_raw[bbox_shell]

        out_dist = distance_transform_edt(~sub_union, sampling=zooms)
        sub_shell = (
            (out_dist > 0)
            & (out_dist <= soft_expand_mm)
            & sub_si
            & (~sub_muscles)
            & (sub_ct >= soft_hu_range[0])
            & (sub_ct <= soft_hu_range[1])
        )
        soft_tissue_shell[bbox_shell] = sub_shell

    save_binary_mask(
        soft_tissue_shell,
        seg_nib,
        os.path.join(case_out_dir, "thoracic_perivertebral_soft_tissue.nii.gz"),
    )


def _process_single_case_worker(task_args):
    case_id = task_args["case_id"]
    try:
        generate_and_save_17_rois(
            ct_path=task_args["ct_path"],
            seg_path=task_args["seg_path"],
            case_out_dir=task_args["case_out_dir"],
            thoracic_rois=task_args["thoracic_rois"],
            erosion_mm=task_args["erosion_mm"],
            bone_max_hu=task_args["bone_max_hu"],
            muscle_hu_range=task_args["muscle_hu_range"],
            soft_expand_mm=task_args["soft_expand_mm"],
            soft_hu_range=task_args["soft_hu_range"],
        )
        return {"status": "ok", "case_id": case_id}
    except Exception as e:
        return {
            "status": "error",
            "case_id": case_id,
            "error": f"{e}\n{traceback.format_exc(limit=2)}",
        }


def is_running_in_spyder():
    return any("SPYDER" in k.upper() for k in os.environ) or (
        "spyder_kernels" in sys.modules
    )


def run_totalsegmentator_with_cuda(img_path, raw_seg_path, ts_subset, ts_device, gpu_id=0):
    """执行 TotalSegmentator 分割，实时监测并打印本例 GPU 显存峰值与运行耗时"""
    use_gpu = ts_device.startswith("gpu")
    if use_gpu:
        torch.cuda.reset_peak_memory_stats(gpu_id)

    t0 = time.time()
    try:
        totalsegmentator(
            input=img_path,
            output=raw_seg_path,
            task="total",
            roi_subset=ts_subset,
            ml=True,
            fast=not use_gpu,
            statistics=False,
            quiet=True,
            device=ts_device,
        )
    except RuntimeError as e:
        if "out of memory" in str(e).lower() and use_gpu:
            print(
                "    [显存预警] 当前 CT 体积较大触发 8GB 显存上限，清理缓存后自动切换 fast=True 高速重试..."
            )
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(gpu_id)
            totalsegmentator(
                input=img_path,
                output=raw_seg_path,
                task="total",
                roi_subset=ts_subset,
                ml=True,
                fast=True,
                statistics=False,
                quiet=True,
                device=ts_device,
            )
        else:
            raise
    finally:
        elapsed = time.time() - t0
        if use_gpu:
            status_str = get_gpu_memory_status(gpu_id)
            print(f"    [分割完成] 耗时: {elapsed:.1f}s | {status_str}")
            gc.collect()
            torch.cuda.empty_cache()
        else:
            print(f"    [分割完成] CPU 耗时: {elapsed:.1f}s")


def main():
    # ==================== 参数配置区 ====================
    input_dir = os.path.abspath(r"C:\Users\cnn17\.spyder-py3\d")

    raw_seg_dir = os.path.join(input_dir, "seg_raw_thoracic")
    final_roi_dir = os.path.join(input_dir, "seg_final_separate_rois")
    os.makedirs(raw_seg_dir, exist_ok=True)
    os.makedirs(final_roi_dir, exist_ok=True)

    valid_ts_names = set(class_map["total"].values())
    thoracic_rois = [
        f"vertebrae_T{i}" for i in range(1, 13) if f"vertebrae_T{i}" in valid_ts_names
    ]
    muscle_rois = [
        m for m in ["autochthon_left", "autochthon_right"] if m in valid_ts_names
    ]
    ts_subset = thoracic_rois + muscle_rois

    # 解剖掩膜提取参数
    EROSION_MM = 2.0
    BONE_MAX_HU = 600.0
    MUSCLE_HU_RANGE = (-29.0, 150.0)
    SOFT_EXPAND_MM = 10.0
    SOFT_HU_RANGE = (-190.0, 150.0)

    GPU_ID = 0
    TS_DEVICE, device_info = setup_cuda_environment(gpu_id=GPU_ID)

    if is_running_in_spyder():
        NUM_WORKERS = 1
    else:
        cpu_total = os.cpu_count() or 4
        NUM_WORKERS = max(1, min(8, cpu_total // 2))
    # ===================================================

    print("=" * 78)
    print(f"计算设备: {device_info}")
    if TS_DEVICE.startswith("gpu"):
        print(f"初始显存状态: {get_gpu_memory_status(GPU_ID)}")
    print(f"输入与输出根目录: {input_dir}")
    print(f"ROI 输出目录: {final_roi_dir}")
    print(f"目标输出: 仅生成并保存 {len(TARGET_17_ROIS)} 个独立 ROI (.nii.gz) | 进程数: {NUM_WORKERS}")
    print("=" * 78)

    input_files = sorted(glob.glob(os.path.join(input_dir, "*.nii.gz")))
    if not input_files:
        print(f"未在 {input_dir} 下找到 .nii.gz 文件，请检查路径！")
        return

    print(f"共检测到 {len(input_files)} 个待处理 NIfTI 文件。")

    # ==================== 第一阶段：GPU 加速 TotalSegmentator 分割 ====================
    print("\n--- [阶段 1/2] 开始执行 TotalSegmentator 胸椎与竖脊肌分割 ---")
    pending_tasks = []

    for idx, img_path in enumerate(input_files, 1):
        case_id = os.path.basename(img_path).replace(".nii.gz", "")
        case_out_dir = os.path.join(final_roi_dir, case_id)

        if is_case_completed(case_out_dir):
            print(f"[{idx}/{len(input_files)}] 跳过已生成全部 17 个 ROI 的病例: {case_id}")
            continue

        raw_seg_path = os.path.join(raw_seg_dir, f"{case_id}_raw.nii.gz")

        if not os.path.exists(raw_seg_path):
            print(f"[{idx}/{len(input_files)}] 正在分割 ({TS_DEVICE}): {case_id}")
            try:
                run_totalsegmentator_with_cuda(
                    img_path=img_path,
                    raw_seg_path=raw_seg_path,
                    ts_subset=ts_subset,
                    ts_device=TS_DEVICE,
                    gpu_id=GPU_ID,
                )
            except Exception as e:
                print(f"  [失败] {case_id} 分割出错: {e}")
                continue
        else:
            print(f"[{idx}/{len(input_files)}] 复用已有分割掩膜: {case_id}")

        pending_tasks.append(
            {
                "case_id": case_id,
                "ct_path": img_path,
                "seg_path": raw_seg_path,
                "case_out_dir": case_out_dir,
                "thoracic_rois": thoracic_rois,
                "erosion_mm": EROSION_MM,
                "bone_max_hu": BONE_MAX_HU,
                "muscle_hu_range": MUSCLE_HU_RANGE,
                "soft_expand_mm": SOFT_EXPAND_MM,
                "soft_hu_range": SOFT_HU_RANGE,
            }
        )

    # ==================== 第二阶段：生成并保存 17 个独立 ROI 掩膜 ====================
    if not pending_tasks:
        print("\n所有病例的 17 个 ROI 均已生成完毕。")
    elif NUM_WORKERS == 1:
        print(f"\n--- [阶段 2/2] 单进程模式生成并保存 17 个 ROI ({len(pending_tasks)} 例) ---")
        for finished_count, task in enumerate(pending_tasks, 1):
            case_id = task["case_id"]
            t_ext = time.time()
            try:
                generate_and_save_17_rois(
                    ct_path=task["ct_path"],
                    seg_path=task["seg_path"],
                    case_out_dir=task["case_out_dir"],
                    thoracic_rois=task["thoracic_rois"],
                    erosion_mm=task["erosion_mm"],
                    bone_max_hu=task["bone_max_hu"],
                    muscle_hu_range=task["muscle_hu_range"],
                    soft_expand_mm=task["soft_expand_mm"],
                    soft_hu_range=task["soft_hu_range"],
                )
                print(
                    f"[{finished_count}/{len(pending_tasks)}] 完成 17 个 ROI 保存: {case_id} "
                    f"(耗时 {time.time() - t_ext:.1f}s)"
                )
            except Exception:
                print(
                    f"[{finished_count}/{len(pending_tasks)}] [失败] {case_id} 出错:\n"
                    f"{traceback.format_exc(limit=2)}"
                )
    else:
        print(
            f"\n--- [阶段 2/2] 启动 {NUM_WORKERS} 个进程并行生成并保存 17 个 ROI ({len(pending_tasks)} 例) ---"
        )
        finished_count = 0
        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
            future_to_case = {
                executor.submit(_process_single_case_worker, task): task["case_id"]
                for task in pending_tasks
            }
            for future in as_completed(future_to_case):
                finished_count += 1
                case_id = future_to_case[future]
                try:
                    res = future.result()
                except Exception as e:
                    print(
                        f"[{finished_count}/{len(pending_tasks)}] [崩溃] {case_id} 子进程异常: {e}"
                    )
                    continue

                if res["status"] == "ok":
                    print(
                        f"[{finished_count}/{len(pending_tasks)}] 完成 17 个 ROI 保存: {case_id}"
                    )
                else:
                    print(
                        f"[{finished_count}/{len(pending_tasks)}] [失败] {case_id} 出错:\n{res['error']}"
                    )

    print(f"\n全部完成！所有病例的 17 个独立 ROI 已保存至: {final_roi_dir}")


if __name__ == "__main__":
    main()