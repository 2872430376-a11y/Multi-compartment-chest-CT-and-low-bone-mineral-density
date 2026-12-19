import os
import re
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from scipy.stats import mannwhitneyu, chi2_contingency, norm, shapiro, ttest_ind
import statsmodels.api as sm
import shap

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score, accuracy_score, recall_score,
    f1_score, confusion_matrix, roc_curve, brier_score_loss
)

warnings.filterwarnings("ignore")

# ==========================================
# 全局 SCI 期刊绘图风格配置 (Arial, 纯白无网格, 600 DPI TIFF)
# ==========================================
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "axes.linewidth": 1.1,
    "xtick.major.width": 1.1,
    "ytick.major.width": 1.1,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white"
})

def style_axis(ax, hide_top=True, hide_right=True):
    ax.set_facecolor("white")
    ax.grid(False)
    if hide_top:
        ax.spines["top"].set_visible(False)
    if hide_right:
        ax.spines["right"].set_visible(False)

def add_panel_label(ax, label, x=-0.12, y=1.10):
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=15, fontweight="bold", va="bottom", ha="left", color="#111111"
    )

def save_sci_figure(fig, save_dir, base_name):
    """仅导出 600 DPI LZW 无损压缩 TIFF 图像"""
    tiff_path = os.path.join(save_dir, f"{base_name}.tiff")
    fig.savefig(
        tiff_path, dpi=600, format="tiff",
        pil_kwargs={"compression": "tiff_lzw"},
        bbox_inches="tight", pad_inches=0.18
    )
    print(f"已导出 SCI 高清图: {base_name}.tiff (600 DPI)")

def is_metadata_col(col_name):
    """过滤 ID、PyRadiomics diagnostics_* 元数据及无名索引列"""
    c_low = str(col_name).strip().lower()
    exact_meta = {"label", "id", "patientid", "patient_id", "case_id", "subject_id", "name", "filename", "dicom_id"}
    if c_low in exact_meta:
        return True
    if c_low.startswith("diagnostics_") or c_low.startswith("unnamed:"):
        return True
    return False

def clean_feature_label(name):
    """精简并美化临床、形态学(Morph)、HU及影像组学特征命名"""
    clin_map = {
        "age (years)": "Age (years)",
        "sex": "Sex",
        "weight (kg)": "Weight (kg)",
        "height (cm)": "Height (cm)",
        "bmi (kg/m²)": "BMI (kg/m²)"
    }
    if name in clin_map:
        return clin_map[name]

    s = str(name)
    s = (s.replace("thoracic_total_perivertebral_muscle_", "Perivert_Muscle | ")
          .replace("thoracic_erector_spinae_bilateral_", "Erector_Bi | ")
          .replace("thoracic_erector_spinae_left_", "Erector_L | ")
          .replace("thoracic_erector_spinae_right_", "Erector_R | ")
          .replace("thoracic_perivertebral_soft_tissue_", "Soft_Tissue | ")
          .replace("vertebrae_", "")
          .replace("_trabecular_", " | "))
    s = re.sub(r"log-sigma-(\d+)-(\d+)-mm-3D_", r"LoG(\1.\2mm)_", s)
    s = re.sub(r"wavelet-([LH]{3})_", r"W(\1)_", s)
    s = s.replace("original_", "Orig_")
    s = (s.replace("firstorder_", "FO_")
          .replace("shape_", "Shape_")
          .replace("glrlm_", "GLRLM_")
          .replace("glcm_", "GLCM_")
          .replace("glszm_", "GLSZM_")
          .replace("gldm_", "GLDM_")
          .replace("ngtdm_", "NGTDM_")
          .replace("Percentile", "Pct")
          .replace("GrayLevelVariance", "GLV")
          .replace("morph_", "Morph_")
          .replace("_hu_", "_HU_"))
    return s

def find_youden_threshold(y_true, y_prob):
    """严格基于训练集计算约登指数 (Youden Index) 最佳临床截断阈值"""
    fpr, tpr, thrs = roc_curve(y_true, y_prob)
    youden_idx = np.argmax(tpr - fpr)
    best_thr = float(thrs[youden_idx])
    if not np.isfinite(best_thr) or best_thr <= 0.0 or best_thr >= 1.0:
        return 0.5
    return best_thr

def select_clinical_features(X_clin_df, y_arr, clin_cols):
    """单因素 + 多因素 Logistic 回归筛选独立临床预测因子 (P < 0.05)"""
    uni_records, sig_uni_cols = [], []
    for col in clin_cols:
        try:
            m_u = sm.Logit(y_arr, sm.add_constant(X_clin_df[[col]])).fit(disp=False)
            or_u = np.exp(m_u.params[col])
            ci_l, ci_h = np.exp(m_u.conf_int().loc[col])
            p_u = m_u.pvalues[col]
        except Exception:
            or_u, ci_l, ci_h, p_u = np.nan, np.nan, np.nan, 1.0
        uni_records.append({
            "Clinical_Variable": col,
            "Univariate_OR (95% CI)": f"{or_u:.3f} ({ci_l:.3f}-{ci_h:.3f})" if np.isfinite(or_u) else "—",
            "Univariate_P": "<0.001" if p_u < 0.001 else f"{p_u:.4f}"
        })
        if p_u < 0.05:
            sig_uni_cols.append(col)

    if not sig_uni_cols:
        sig_uni_cols = list(clin_cols)

    table2_df = pd.DataFrame(uni_records)
    multi_or_list, multi_p_list, selected_cols = [], [], []
    try:
        m_multi = sm.Logit(y_arr, sm.add_constant(X_clin_df[sig_uni_cols])).fit(disp=False)
        for col in clin_cols:
            if col in sig_uni_cols:
                or_m = np.exp(m_multi.params[col])
                ci_l, ci_h = np.exp(m_multi.conf_int().loc[col])
                p_m = m_multi.pvalues[col]
                multi_or_list.append(f"{or_m:.3f} ({ci_l:.3f}-{ci_h:.3f})")
                multi_p_list.append("<0.001" if p_m < 0.001 else f"{p_m:.4f}")
                if p_m < 0.05:
                    selected_cols.append(col)
            else:
                multi_or_list.append("—")
                multi_p_list.append("—")
    except Exception:
        multi_or_list = ["—"] * len(clin_cols)
        multi_p_list = ["—"] * len(clin_cols)

    if not selected_cols:
        selected_cols = sig_uni_cols.copy()

    table2_df["Multivariate_OR (95% CI)"] = multi_or_list
    table2_df["Multivariate_P"] = multi_p_list
    return selected_cols, table2_df

# ==========================================
# 自定义防泄露影像特征选择转换器 (ANOVA排序 -> 去冗余 -> LASSO 1-SE 安全兜底)
# ==========================================
class RadiomicsFeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, top_k=500, corr_threshold=0.85, min_features=8, max_features=15, random_state=42):
        self.top_k = top_k
        self.corr_threshold = corr_threshold
        self.min_features = min_features
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        # 1. 零方差过滤
        self.vt_ = VarianceThreshold(threshold=1e-5)
        X_vt = self.vt_.fit_transform(X)
        idx_vt = np.where(self.vt_.get_support())[0]

        # 2. 单变量 ANOVA 初筛
        k = min(self.top_k, X_vt.shape[1])
        self.skb_ = SelectKBest(score_func=f_classif, k=k)
        X_skb = self.skb_.fit_transform(X_vt, y)
        idx_skb = idx_vt[self.skb_.get_support()]

        # 3. 先按 ANOVA F 值降序排列，再做相关性去冗余（优先保留高区分度特征）
        f_scores = np.nan_to_num(self.skb_.scores_[self.skb_.get_support()], nan=0.0)
        self.f_order_ = np.argsort(f_scores)[::-1]
        X_ord = X_skb[:, self.f_order_]
        idx_ord = idx_skb[self.f_order_]

        corr_mat = np.abs(np.corrcoef(X_ord, rowvar=False))
        corr_mat = np.nan_to_num(corr_mat, nan=0.0)
        to_drop = [c for c in range(corr_mat.shape[1]) if any(corr_mat[:c, c] > self.corr_threshold)]
        self.keep_corr_ = np.ones(corr_mat.shape[1], dtype=bool)
        self.keep_corr_[to_drop] = False

        X_corr = X_ord[:, self.keep_corr_]
        idx_corr = idx_ord[self.keep_corr_]

        # 4. LASSO 1-SE 准则内部正则化搜索
        cs = np.logspace(-2.2, 1.0, 60)
        inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        path_coefs, path_nz, path_mean, path_se = [], [], [], []

        for c_val in cs:
            clf = LogisticRegression(C=c_val, penalty="l1", solver="liblinear", random_state=self.random_state)
            clf.fit(X_corr, y)
            w = clf.coef_.ravel()
            nz = int(np.sum(np.abs(w) > 1e-5))

            fold_aucs = []
            for tr_i, va_i in inner_cv.split(X_corr, y):
                m_tmp = LogisticRegression(C=c_val, penalty="l1", solver="liblinear", random_state=self.random_state)
                m_tmp.fit(X_corr[tr_i], y[tr_i])
                p_va = m_tmp.predict_proba(X_corr[va_i])[:, 1]
                fold_aucs.append(roc_auc_score(y[va_i], p_va))

            path_coefs.append(w)
            path_nz.append(nz)
            path_mean.append(np.mean(fold_aucs))
            path_se.append(np.std(fold_aucs, ddof=1) / np.sqrt(len(fold_aucs)))

        self.cs_ = cs
        self.lambdas_ = 1.0 / cs
        self.path_coefs_ = np.array(path_coefs)
        self.path_nz_ = np.array(path_nz)
        self.path_mean_ = np.array(path_mean)
        self.path_se_ = np.array(path_se)

        valid_range = np.where((self.path_nz_ >= self.min_features) & (self.path_nz_ <= self.max_features))[0]
        if len(valid_range) > 0:
            max_auc_idx = valid_range[int(np.argmax(self.path_mean_[valid_range]))]
            threshold_1se = self.path_mean_[max_auc_idx] - self.path_se_[max_auc_idx]
            candidates_1se = [idx for idx in valid_range if self.path_mean_[idx] >= threshold_1se]
            best_idx = candidates_1se[0]
        else:
            nz_ge_min = np.where(self.path_nz_ >= self.min_features)[0]
            best_idx = nz_ge_min[0] if len(nz_ge_min) > 0 else int(np.argmax(self.path_mean_))

        self.best_c_ = cs[best_idx]
        self.best_lambda_ = self.lambdas_[best_idx]
        self.best_cv_auc_ = self.path_mean_[best_idx]

        self.lasso_final_ = LogisticRegression(C=self.best_c_, penalty="l1", solver="liblinear", random_state=self.random_state)
        self.lasso_final_.fit(X_corr, y)
        coef = self.lasso_final_.coef_.ravel()
        self.lasso_mask_ = np.abs(coef) > 1e-5

        # 安全兜底：严格避免选取零权重特征；若非零特征仍为空，按 ANOVA F 值 Top min_features 回退并用 L2 拟合权重
        if self.lasso_mask_.sum() == 0:
            fallback_k = min(self.min_features, X_corr.shape[1])
            self.lasso_mask_ = np.zeros_like(coef, dtype=bool)
            self.lasso_mask_[:fallback_k] = True
            l2_fb = LogisticRegression(C=1.0, penalty="l2", max_iter=1000, random_state=self.random_state)
            l2_fb.fit(X_corr[:, self.lasso_mask_], y)
            self.selected_indices_ = idx_corr[self.lasso_mask_]
            self.final_coefs_ = l2_fb.coef_.ravel()
            self.intercept_ = float(l2_fb.intercept_[0])
        else:
            if self.lasso_mask_.sum() > self.max_features:
                nz_idx = np.where(self.lasso_mask_)[0]
                top_nz = nz_idx[np.argsort(np.abs(coef[nz_idx]))[::-1][:self.max_features]]
                self.lasso_mask_ = np.zeros_like(coef, dtype=bool)
                self.lasso_mask_[top_nz] = True
            self.selected_indices_ = idx_corr[self.lasso_mask_]
            self.final_coefs_ = coef[self.lasso_mask_]
            self.intercept_ = float(self.lasso_final_.intercept_[0])

        self.n_vt_ = len(idx_vt)
        self.n_skb_ = len(idx_skb)
        self.n_corr_ = len(idx_corr)
        return self

    def transform(self, X):
        X_vt = self.vt_.transform(X)
        X_skb = self.skb_.transform(X_vt)[:, self.f_order_]
        X_corr = X_skb[:, self.keep_corr_]
        return X_corr[:, self.lasso_mask_]

# ==========================================
# 参数设置
# ==========================================
TARGET_MIN = 8
TARGET_MAX = 15
CORR_THRESHOLD = 0.85
TOP_K_UNIVARIATE = 500          # 适配新增 morph + HU 高维特征，放宽初筛至 Top 500
N_BOOTSTRAP = 1000
USE_YOUDEN_THRESHOLD = True     # True: 训练集约登指数最佳阈值; False: 默认 0.5
CLINICAL_COLS = ["sex", "age (years)", "weight (kg)", "height (cm)", "bmi (kg/m²)"]
SHAP_COHORT = "External_Test"   # 可选 "External_Test" 或 "Internal_Test"

# ==========================================
# 1. 读取数据（自动兼容新版 to.zip 或已解压目录）
# ==========================================
data_dir = r"C:\Users\cnn17\Desktop\total_1"
zip_path = os.path.join(data_dir, "to.zip")
dev_csv_path = os.path.join(data_dir, "to", "clinical_radiomics_morph_hu_total.csv")
val_csv_path = os.path.join(data_dir, "to", "clinical_radiomics_morph_hu_total_val.csv")

if os.path.exists(zip_path):
    with zipfile.ZipFile(zip_path, "r") as z:
        csv_files = [n for n in z.namelist() if n.lower().endswith(".csv") and not os.path.basename(n).startswith("._")]
        dev_name = [n for n in csv_files if "val" not in os.path.basename(n).lower()][0]
        val_name = [n for n in csv_files if "val" in os.path.basename(n).lower()][0]
        print(f"[压缩包加载] 开发集: {dev_name} | 外部测试集: {val_name}")
        with z.open(dev_name) as f1:
            df_dev = pd.read_csv(f1)
        with z.open(val_name) as f2:
            df_ext = pd.read_csv(f2)
elif os.path.exists(dev_csv_path) and os.path.exists(val_csv_path):
    df_dev = pd.read_csv(dev_csv_path)
    df_ext = pd.read_csv(val_csv_path)
else:
    raise FileNotFoundError(f"在 {data_dir} 下未找到 to.zip 或解压后的 clinical_radiomics_morph_hu_total(.csv/_val.csv)。")

y_dev = (df_dev["label"].isin([1, 2])).astype(int).values
y_ext = (df_ext["label"].isin([1, 2])).astype(int).values

# 严格过滤非特征元数据列，仅保留开发集与外部测试集共有的数值型影像/形态/HU特征
dev_num_cols = set(df_dev.select_dtypes(include=[np.number]).columns)
ext_num_cols = set(df_ext.select_dtypes(include=[np.number]).columns)
common_num_cols = dev_num_cols & ext_num_cols

imaging_cols = np.array([
    c for c in df_dev.columns
    if (c in common_num_cols) and (c not in CLINICAL_COLS) and (not is_metadata_col(c))
])
n_raw_img = len(imaging_cols)

X_clin_dev = df_dev[CLINICAL_COLS].copy().reset_index(drop=True)
X_clin_ext = df_ext[CLINICAL_COLS].copy().reset_index(drop=True)
X_rad_dev = df_dev[imaging_cols].replace([np.inf, -np.inf], np.nan).values
X_rad_ext = df_ext[imaging_cols].replace([np.inf, -np.inf], np.nan).values

print(f"[开发队列] 总样本数: {len(y_dev)} | 阴性(0): {(y_dev == 0).sum()}, 阳性(1): {(y_dev == 1).sum()}")
print(f"[外部测试] 总样本数: {len(y_ext)} | 阴性(0): {(y_ext == 0).sum()}, 阳性(1): {(y_ext == 1).sum()}")
print(f"[特征结构] 临床特征: {len(CLINICAL_COLS)} 个, 影像+形态+HU 特征: {n_raw_img} 个")

# ==========================================
# 2. 开发队列分层划分：训练集 (80%) + 内部测试集 (20%)
# ==========================================
idx_all = np.arange(len(y_dev))
idx_train, idx_test = train_test_split(idx_all, test_size=0.2, random_state=42, stratify=y_dev)

y_train, y_test = y_dev[idx_train], y_dev[idx_test]
X_clin_train = X_clin_dev.iloc[idx_train].reset_index(drop=True)
X_clin_test = X_clin_dev.iloc[idx_test].reset_index(drop=True)
X_rad_train_raw, X_rad_test_raw = X_rad_dev[idx_train], X_rad_dev[idx_test]

# ==========================================
# 2.1 生成论文 Table 1：三队列基线临床特征统计表（正态性自适应）
# ==========================================
normality_map = {}
for col in CLINICAL_COLS:
    if col != "sex":
        vals_tr = X_clin_train[col].dropna()
        _, p_sw = shapiro(vals_tr) if len(vals_tr) <= 5000 else (0, 0.0)
        normality_map[col] = (p_sw >= 0.05)

def summarize_cohort(df_c, y_c):
    res = {"Total (n)": f"{len(y_c)} (Neg={np.sum(y_c==0)}, Pos={np.sum(y_c==1)})"}
    for col in CLINICAL_COLS:
        if col == "sex":
            n_m = int((df_c[col] == 1).sum())
            res["Sex (Male, n%)"] = f"{n_m} ({n_m / len(df_c) * 100:.1f}%)"
        else:
            s = df_c[col].dropna()
            if normality_map[col]:
                res[col] = f"{s.mean():.2f} ± {s.std():.2f}"
            else:
                q1, med, q3 = np.percentile(s, [25, 50, 75])
                res[col] = f"{med:.2f} ({q1:.2f}-{q3:.2f})"
    return res

table1_rows = []
tr_sum = summarize_cohort(X_clin_train, y_train)
te_sum = summarize_cohort(X_clin_test, y_test)
ex_sum = summarize_cohort(X_clin_ext, y_ext)

for key in tr_sum.keys():
    if key == "Total (n)":
        p_tr_grp, test_used = "—", "—"
    elif key == "Sex (Male, n%)":
        _, p_v, _, _ = chi2_contingency(pd.crosstab(X_clin_train["sex"], y_train))
        p_tr_grp = "<0.001" if p_v < 0.001 else f"{p_v:.3f}"
        test_used = "Chi-square"
    else:
        g0 = X_clin_train.loc[y_train == 0, key].dropna()
        g1 = X_clin_train.loc[y_train == 1, key].dropna()
        if normality_map[key]:
            _, p_v = ttest_ind(g0, g1, equal_var=False)
            test_used = "Welch t-test (Mean±SD)"
        else:
            _, p_v = mannwhitneyu(g0, g1)
            test_used = "Mann-Whitney U (Median, IQR)"
        p_tr_grp = "<0.001" if p_v < 0.001 else f"{p_v:.3f}"

    table1_rows.append({
        "Characteristic": key,
        f"Training Cohort (n={len(y_train)})": tr_sum[key],
        f"Internal Test Cohort (n={len(y_test)})": te_sum[key],
        f"External Test Cohort (n={len(y_ext)})": ex_sum[key],
        "P-value (Train Neg vs Pos)": p_tr_grp,
        "Statistical_Test": test_used
    })

table1_df = pd.DataFrame(table1_rows)
print("\n================ Table 1: 三队列基线临床特征统计表 ================")
print(table1_df.to_string(index=False))
table1_df.to_csv(os.path.join(data_dir, "Table1_Baseline_Clinical_Characteristics.csv"), index=False, encoding="utf-8-sig")

# ==========================================
# 2.2 生成论文 Table 2：训练集临床特征单因素 & 多因素 Logistic 回归分析
# ==========================================
selected_clinical_cols, table2_df = select_clinical_features(X_clin_train, y_train, CLINICAL_COLS)
print("\n================ Table 2: 临床特征单因素与多因素回归分析 ================")
print(table2_df.to_string(index=False))
print(f"独立临床预测因子 (多因素 P < 0.05): {selected_clinical_cols}")
table2_df.to_csv(os.path.join(data_dir, "Table2_Univariate_Multivariate_Clinical.csv"), index=False, encoding="utf-8-sig")

# ==========================================
# 3. 影像+形态+HU 特征筛选管道 (严格仅在训练集拟合)
# ==========================================
prep_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("selector", RadiomicsFeatureSelector(
        top_k=TOP_K_UNIVARIATE,
        corr_threshold=CORR_THRESHOLD,
        min_features=TARGET_MIN,
        max_features=TARGET_MAX,
        random_state=42
    ))
])

X_rad_train_final = prep_pipe.fit_transform(X_rad_train_raw, y_train)
X_rad_test_final = prep_pipe.transform(X_rad_test_raw)
X_rad_ext_final = prep_pipe.transform(X_rad_ext)

selector_obj = prep_pipe.named_steps["selector"]
final_rad_features = imaging_cols[selector_obj.selected_indices_]
final_coefs = selector_obj.final_coefs_
intercept = selector_obj.intercept_
n_rad_final = len(final_rad_features)

# 临床特征标准化（严格仅在训练集拟合）
clin_scaler = StandardScaler()
X_clin_tr_sc = clin_scaler.fit_transform(X_clin_train[selected_clinical_cols])
X_clin_te_sc = clin_scaler.transform(X_clin_test[selected_clinical_cols])
X_clin_ex_sc = clin_scaler.transform(X_clin_ext[selected_clinical_cols])

# 构建动态维度特征级融合矩阵
fused_raw_names = list(selected_clinical_cols) + list(final_rad_features)
fused_clean_names = [clean_feature_label(c) for c in fused_raw_names]
n_fused = len(fused_raw_names)

X_fused_train = np.column_stack([X_clin_tr_sc, X_rad_train_final])
X_fused_test = np.column_stack([X_clin_te_sc, X_rad_test_final])
X_fused_ext = np.column_stack([X_clin_ex_sc, X_rad_ext_final])

print(f"\n[影像+形态+HU筛选] 原始: {n_raw_img} -> 零方差: {selector_obj.n_vt_} -> ANOVA: {selector_obj.n_skb_} -> 去冗余: {selector_obj.n_corr_} -> LASSO(1-SE): {n_rad_final} (最优 lambda={selector_obj.best_lambda_:.4f})")
print(f"[特征级融合] 最终融合建模特征数: {n_fused} 个 ({len(selected_clinical_cols)} 临床 + {n_rad_final} 影像/形态/HU)")

# ==========================================
# FIGURE 1: 四阶段特征筛选全流程组合图
# ==========================================
fig1 = plt.figure(figsize=(12.4, 9.0))
gs1 = gridspec.GridSpec(2, 2, height_ratios=[0.95, 1.15], hspace=0.65, wspace=0.28)

ax1_a = fig1.add_subplot(gs1[0, :])
style_axis(ax1_a)
add_panel_label(ax1_a, "A", x=-0.05, y=1.06)

stages = [
    "1. Raw Radiomics\n+ Morph & HU",
    "2. Variance\nThreshold",
    f"3. ANOVA F-test\n(Top {TOP_K_UNIVARIATE})",
    f"4. Correlation Filter\n(|r| $\\leq$ {CORR_THRESHOLD})",
    "5. LASSO (1-SE)\nSelected"
]
counts = [n_raw_img, selector_obj.n_vt_, selector_obj.n_skb_, selector_obj.n_corr_, n_rad_final]
stage_colors = ["#8D99AE", "#5C7AEA", "#3D5A80", "#2A9D8F", "#E63946"]

bars = ax1_a.bar(stages, counts, color=stage_colors, width=0.40, edgecolor="#222222", linewidth=0.7)
ax1_a.set_yscale("log")
ax1_a.set_ylim([1, n_raw_img * 6.5])
ax1_a.set_ylabel("Number of Features (Log Scale)")
ax1_a.set_title("Multi-Stage Feature Reduction Pipeline (Training Cohort)", pad=14)
for bar, cnt in zip(bars, counts):
    ax1_a.text(bar.get_x() + bar.get_width() / 2.0, cnt * 1.28, f"{cnt:,}",
               ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#111111")

log_lambdas = np.log10(selector_obj.lambdas_)
best_log_lambda = np.log10(selector_obj.best_lambda_)

ax1_b = fig1.add_subplot(gs1[1, 0])
style_axis(ax1_b)
add_panel_label(ax1_b, "B", x=-0.13, y=1.16)
highlight_palette = ["#E63946", "#1D3557", "#2A9D8F", "#F4A261", "#457B9D", "#9B5DE5", "#00BBF9", "#F15BB5"]
hl_idx = 0
for j in range(selector_obj.path_coefs_.shape[1]):
    if selector_obj.lasso_mask_[j]:
        ax1_b.plot(log_lambdas, selector_obj.path_coefs_[:, j], color=highlight_palette[hl_idx % len(highlight_palette)], lw=1.8, alpha=0.95)
        hl_idx += 1
    else:
        ax1_b.plot(log_lambdas, selector_obj.path_coefs_[:, j], color="#DCDCDC", lw=0.7, alpha=0.55)

ax1_b.axvline(best_log_lambda, color="#E63946", linestyle="--", lw=1.5,
              label=f"Optimal $\\lambda$ = {selector_obj.best_lambda_:.2f} ({n_rad_final} features)")
ax1_b.axhline(0, color="#444444", linestyle=":", lw=0.9)
ax1_b.set_xlabel("Log10($\\lambda$)")
ax1_b.set_ylabel("LASSO Coefficients")
ax1_b.set_title("LASSO Coefficient Profiles", pad=34)
ax1_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=9)

ax1_c = fig1.add_subplot(gs1[1, 1])
style_axis(ax1_c, hide_top=False)
add_panel_label(ax1_c, "C", x=-0.13, y=1.16)
ax1_c.fill_between(log_lambdas, selector_obj.path_mean_ - selector_obj.path_se_,
                   selector_obj.path_mean_ + selector_obj.path_se_, color="#E63946", alpha=0.15, label="Mean $\\pm$ SE")
ax1_c.plot(log_lambdas, selector_obj.path_mean_, color="#E63946", lw=2.0, marker="o", markersize=3.5, label="5-Fold CV AUC")
ax1_c.axvline(best_log_lambda, color="#1D3557", linestyle="--", lw=1.5,
              label=f"1-SE $\\lambda$ (AUC = {selector_obj.best_cv_auc_:.3f})")
ax1_c.set_xlabel("Log10($\\lambda$)")
ax1_c.set_ylabel("5-Fold Cross-Validation AUC")
ax1_c.set_title("Tuning Parameter Selection (1-SE Rule)", pad=34)
ax1_c.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=9)

ax1_top = ax1_c.twiny()
ax1_top.set_xlim(ax1_c.get_xlim())
asc_idx = np.argsort(log_lambdas)
log_lam_asc = log_lambdas[asc_idx]
nz_asc = selector_obj.path_nz_[asc_idx]
cand_indices = np.linspace(0, len(log_lam_asc) - 1, 7, dtype=int)
unique_ticks, unique_labels, seen_labels = [], [], set()
for idx_t in cand_indices:
    lbl = int(nz_asc[idx_t])
    if lbl not in seen_labels:
        unique_ticks.append(log_lam_asc[idx_t])
        unique_labels.append(lbl)
        seen_labels.add(lbl)

ax1_top.set_xticks(unique_ticks)
ax1_top.set_xticklabels(unique_labels, fontsize=9, color="#1D3557", fontweight="bold")
ax1_top.set_xlabel("Number of Non-zero Features", fontsize=9.5, color="#1D3557", labelpad=5)
ax1_top.spines["right"].set_visible(False)

save_sci_figure(fig1, data_dir, "Figure1_Feature_Selection_Pipeline")
plt.show()

# ==========================================
# FIGURE 2: 影像/形态/HU 特征权重 (Panel A) + 融合特征相关性验证热图 (Panel B)
# ==========================================
feat_df = pd.DataFrame({
    "Feature": final_rad_features,
    "CleanName": [clean_feature_label(n) for n in final_rad_features],
    "LASSO_Coef": final_coefs,
    "Abs_Coef": np.abs(final_coefs)
}).sort_values(by="LASSO_Coef", ascending=True).reset_index(drop=True)

fig2 = plt.figure(figsize=(10.8, 9.8))
gs2 = gridspec.GridSpec(2, 1, height_ratios=[0.90, 1.20], hspace=0.42)

ax2_a = fig2.add_subplot(gs2[0])
style_axis(ax2_a)
add_panel_label(ax2_a, "A", x=-0.30, y=1.08)

y_labels_a = [f"F{i+1}: {row['CleanName']}" for i, row in feat_df.iterrows()]
bar_colors = ["#E63946" if w > 0 else "#2B5B84" for w in feat_df["LASSO_Coef"]]
bars_w = ax2_a.barh(y_labels_a, feat_df["LASSO_Coef"], color=bar_colors, height=0.58, edgecolor="#222222", linewidth=0.6)
ax2_a.axvline(0, color="#222222", lw=1.0)
ax2_a.set_xlabel("LASSO Weight Coefficient")
ax2_a.set_title("Selected Imaging Features (Radiomics/Morph/HU) and LASSO Coefficients", pad=12)
ax2_a.tick_params(axis="y", labelsize=9.2)

x_min_w, x_max_w = feat_df["LASSO_Coef"].min(), feat_df["LASSO_Coef"].max()
span_w = max(x_max_w - x_min_w, 0.5)
ax2_a.set_xlim([x_min_w - span_w * 0.16, x_max_w + span_w * 0.18])
for bar, w_val in zip(bars_w, feat_df["LASSO_Coef"]):
    offset = span_w * 0.02 if w_val >= 0 else -span_w * 0.02
    ax2_a.text(w_val + offset, bar.get_y() + bar.get_height() / 2.0, f"{w_val:+.3f}",
               va="center", ha="left" if w_val >= 0 else "right", fontsize=9, fontweight="bold", color="#111111")

ax2_b = fig2.add_subplot(gs2[1])
add_panel_label(ax2_b, "B", x=-0.18, y=1.08)
ordered_rad_indices = [list(final_rad_features).index(f) for f in feat_df["Feature"]]
X_corr_fused_train = np.column_stack([X_clin_tr_sc, X_rad_train_final[:, ordered_rad_indices]])
corr_fused_mat = np.atleast_2d(np.corrcoef(X_corr_fused_train, rowvar=False))

im = ax2_b.imshow(corr_fused_mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="equal")
cbar = plt.colorbar(im, ax=ax2_b, fraction=0.035, pad=0.03)
cbar.set_label("Pearson Correlation (r)", fontsize=9.5, fontweight="bold")
f_tags_fused = [clean_feature_label(c).split(" ")[0] for c in selected_clinical_cols] + [f"F{i+1}" for i in range(n_rad_final)]
ax2_b.set_xticks(np.arange(n_fused))
ax2_b.set_yticks(np.arange(n_fused))
ax2_b.set_xticklabels(f_tags_fused, fontsize=9.2, fontweight="bold")
ax2_b.set_yticklabels(f_tags_fused, fontsize=9.2, fontweight="bold")
ax2_b.set_title(f"Pairwise Correlation Matrix of All {n_fused} Fused Features (Clinical + Imaging)", pad=12)

for i in range(n_fused):
    for j in range(n_fused):
        val = corr_fused_mat[i, j]
        ax2_b.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.3, fontweight="bold",
                   color="white" if abs(val) > 0.55 else "#111111")

save_sci_figure(fig2, data_dir, "Figure2_Selected_Features_Weights_Correlation")
plt.show()

# ==========================================
# 4. 计算三队列 Rad-score、概率校准并导出公式与特征表
# ==========================================
rad_score_train = np.dot(X_rad_train_final, final_coefs) + intercept
rad_score_test = np.dot(X_rad_test_final, final_coefs) + intercept
rad_score_ext = np.dot(X_rad_ext_final, final_coefs) + intercept

rad_calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
rad_calibrator.fit(rad_score_train.reshape(-1, 1), y_train)
rad_train_prob = rad_calibrator.predict_proba(rad_score_train.reshape(-1, 1))[:, 1]
rad_test_prob = rad_calibrator.predict_proba(rad_score_test.reshape(-1, 1))[:, 1]
rad_ext_prob = rad_calibrator.predict_proba(rad_score_ext.reshape(-1, 1))[:, 1]

formula_terms = [f"{intercept:.6f}"] + [f"{'+' if w >= 0 else '-'} {abs(w):.6f} * [{feat}]" for feat, w in zip(final_rad_features, final_coefs)]
rad_formula_str = "Rad_score = " + " ".join(formula_terms)
with open(os.path.join(data_dir, "Rad_score_formula.txt"), "w", encoding="utf-8") as f:
    f.write(rad_formula_str + "\n")
feat_df.sort_values(by="Abs_Coef", ascending=False).drop(columns=["Abs_Coef"]).to_csv(
    os.path.join(data_dir, "selected_radiomics_features_SCI.csv"), index=False, encoding="utf-8-sig"
)

_, p_tr = mannwhitneyu(rad_score_train[y_train == 0], rad_score_train[y_train == 1])
_, p_te = mannwhitneyu(rad_score_test[y_test == 0], rad_score_test[y_test == 1])
_, p_ex = mannwhitneyu(rad_score_ext[y_ext == 0], rad_score_ext[y_ext == 1])

# ==========================================
# 5. 绝对零泄露 5 折嵌套交叉验证 + 融合 ML 模型评估 + Bootstrap 95% CI
# ==========================================
def bootstrap_metrics_ci(y_true, y_prob, y_pred, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    aucs, accs, sens, specs = [], [], [], []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        yt, yp, yd = y_true[idx], y_prob[idx], y_pred[idx]
        aucs.append(roc_auc_score(yt, yp))
        accs.append(accuracy_score(yt, yd))
        sens.append(recall_score(yt, yd))
        tn_b, fp_b, _, _ = confusion_matrix(yt, yd).ravel()
        specs.append(tn_b / (tn_b + fp_b) if (tn_b + fp_b) > 0 else 0.0)

    def fmt_ci(val, arr):
        low, high = np.percentile(arr, [2.5, 97.5])
        return f"{val:.3f} ({low:.3f}-{high:.3f})"

    tn, fp, _, _ = confusion_matrix(y_true, y_pred).ravel()
    spec_val = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return (
        fmt_ci(roc_auc_score(y_true, y_prob), aucs),
        fmt_ci(accuracy_score(y_true, y_pred), accs),
        fmt_ci(recall_score(y_true, y_pred), sens),
        fmt_ci(spec_val, specs)
    )

fused_ml_models = {
    "Fused_LR": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    "Fused_RF": RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=5, random_state=42, n_jobs=-1),
    "Fused_GB": GradientBoostingClassifier(n_estimators=120, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=42),
    "Fused_ET": ExtraTreesClassifier(n_estimators=300, max_depth=6, min_samples_leaf=5, random_state=42, n_jobs=-1),
    "Fused_SVM": SVC(C=1.0, kernel="rbf", probability=True, random_state=42),
    "Fused_KNN": KNeighborsClassifier(n_neighbors=11, weights="distance", metric="minkowski"),
    "Fused_DT": DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=42)
}

outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_folds_data = []
print("\n正在执行绝对零泄露 5 折嵌套验证（每折独立筛选临床与影像/形态/HU特征并融合）...")
for fold_i, (tr_i, va_i) in enumerate(outer_cv.split(X_rad_train_raw, y_train)):
    f_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("selector", RadiomicsFeatureSelector(
            top_k=TOP_K_UNIVARIATE, corr_threshold=CORR_THRESHOLD,
            min_features=TARGET_MIN, max_features=TARGET_MAX, random_state=42 + fold_i
        ))
    ])
    X_r_tr = f_pipe.fit_transform(X_rad_train_raw[tr_i], y_train[tr_i])
    X_r_va = f_pipe.transform(X_rad_train_raw[va_i])
    sel_f = f_pipe.named_steps["selector"]

    rs_tr_f = np.dot(X_r_tr, sel_f.final_coefs_) + sel_f.intercept_
    rs_va_f = np.dot(X_r_va, sel_f.final_coefs_) + sel_f.intercept_
    cal_f = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(rs_tr_f.reshape(-1, 1), y_train[tr_i])
    r_va_p = cal_f.predict_proba(rs_va_f.reshape(-1, 1))[:, 1]

    fold_clin_cols, _ = select_clinical_features(X_clin_train.iloc[tr_i], y_train[tr_i], CLINICAL_COLS)
    c_sc = StandardScaler()
    X_c_tr = c_sc.fit_transform(X_clin_train.iloc[tr_i][fold_clin_cols])
    X_c_va = c_sc.transform(X_clin_train.iloc[va_i][fold_clin_cols])
    m_c = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(X_c_tr, y_train[tr_i])
    c_va_p = m_c.predict_proba(X_c_va)[:, 1]

    X_f_tr = np.column_stack([X_c_tr, X_r_tr])
    X_f_va = np.column_stack([X_c_va, X_r_va])
    cv_folds_data.append((X_f_tr, y_train[tr_i], X_f_va, y_train[va_i], r_va_p, c_va_p))

results_internal, results_external = [], []
internal_probs_dict, external_probs_dict = {}, {}
strict_cv_mean_dict = {}
fitted_fused_models = {}

def record_model_eval(name, tr_prob, te_prob, ex_prob, cv_aucs):
    thr = find_youden_threshold(y_train, tr_prob) if USE_YOUDEN_THRESHOLD else 0.5
    te_pred = (te_prob >= thr).astype(int)
    ex_pred = (ex_prob >= thr).astype(int)
    auc_in, acc_in, sen_in, spe_in = bootstrap_metrics_ci(y_test, te_prob, te_pred, N_BOOTSTRAP)
    auc_ex, acc_ex, sen_ex, spe_ex = bootstrap_metrics_ci(y_ext, ex_prob, ex_pred, N_BOOTSTRAP)
    strict_cv_mean_dict[name] = float(np.mean(cv_aucs))

    results_internal.append({
        "Model": name,
        "Train_AUC": round(roc_auc_score(y_train, tr_prob), 4),
        "Strict_CV_AUC": f"{np.mean(cv_aucs):.4f} ± {np.std(cv_aucs):.4f}",
        "Cutoff_Thr": round(thr, 3),
        "Internal_Test_AUC (95% CI)": auc_in,
        "Accuracy (95% CI)": acc_in,
        "Sensitivity (95% CI)": sen_in,
        "Specificity (95% CI)": spe_in,
        "F1_Score": round(f1_score(y_test, te_pred), 4),
        "Brier_Score": round(brier_score_loss(y_test, te_prob), 4)
    })
    results_external.append({
        "Model": name,
        "Cutoff_Thr": round(thr, 3),
        "External_Test_AUC (95% CI)": auc_ex,
        "Accuracy (95% CI)": acc_ex,
        "Sensitivity (95% CI)": sen_ex,
        "Specificity (95% CI)": spe_ex,
        "F1_Score": round(f1_score(y_ext, ex_pred), 4),
        "Brier_Score": round(brier_score_loss(y_ext, ex_prob), 4)
    })
    internal_probs_dict[name] = te_prob
    external_probs_dict[name] = ex_prob

# 1) 纯临床基准模型
clinical_model = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(X_clin_tr_sc, y_train)
record_model_eval(
    "Clinical",
    clinical_model.predict_proba(X_clin_tr_sc)[:, 1],
    clinical_model.predict_proba(X_clin_te_sc)[:, 1],
    clinical_model.predict_proba(X_clin_ex_sc)[:, 1],
    [roc_auc_score(d[3], d[5]) for d in cv_folds_data]
)

# 2) 纯影像+形态+HU 基准模型 (校准后 Rad-score)
record_model_eval(
    "Radiomics (Rad-score)",
    rad_train_prob, rad_test_prob, rad_ext_prob,
    [roc_auc_score(d[3], d[4]) for d in cv_folds_data]
)

# 3) 融合特征的 7 个机器学习模型
for name, model in fused_ml_models.items():
    fold_aucs = []
    for X_f_tr, y_f_tr, X_f_va, y_f_va, _, _ in cv_folds_data:
        m_c = clone(model).fit(X_f_tr, y_f_tr)
        fold_aucs.append(roc_auc_score(y_f_va, m_c.predict_proba(X_f_va)[:, 1]))

    model.fit(X_fused_train, y_train)
    fitted_fused_models[name] = model
    record_model_eval(
        name,
        model.predict_proba(X_fused_train)[:, 1],
        model.predict_proba(X_fused_test)[:, 1],
        model.predict_proba(X_fused_ext)[:, 1],
        fold_aucs
    )

best_fused_name = max(fitted_fused_models.keys(), key=lambda m: strict_cv_mean_dict[m])
best_fused_model = fitted_fused_models[best_fused_name]
print(f"\n>>> 严格基于嵌套 CV AUC 选出的最优 {n_fused} 特征融合模型: {best_fused_name} (Strict CV AUC = {strict_cv_mean_dict[best_fused_name]:.4f})")

df_res_in = pd.DataFrame(results_internal)
df_res_ex = pd.DataFrame(results_external)
print(f"\n================ Table 3: 内部测试集 (n={len(y_test)}) 模型性能汇总 ================")
print(df_res_in.to_string(index=False))
print(f"\n================ Table 4: 外部测试集 (n={len(y_ext)}) 模型性能汇总 ================")
print(df_res_ex.to_string(index=False))

df_res_in.to_csv(os.path.join(data_dir, "Table3_Model_Performance_Internal_Test.csv"), index=False, encoding="utf-8-sig")
df_res_ex.to_csv(os.path.join(data_dir, "Table4_Model_Performance_External_Test.csv"), index=False, encoding="utf-8-sig")

# ==========================================
# DeLong 检验与 DCA 工具函数
# ==========================================
def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T + 1
    return T2

def _fast_delong(predictions_sorted_transposed, label_1_count):
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]
    tx, ty, tz = np.empty([k, m]), np.empty([k, n]), np.empty([k, m + n])
    for r in range(k):
        tx[r, :] = _compute_midrank(positive_examples[r, :])
        ty[r, :] = _compute_midrank(negative_examples[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - float(m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    return aucs, np.cov(v01) / m + np.cov(v10) / n

def delong_roc_test(ground_truth, pred_one, pred_two):
    ground_truth = np.asarray(ground_truth)
    order = np.argsort(-ground_truth)
    preds = np.vstack((pred_one, pred_two))[:, order]
    aucs, delongcov = _fast_delong(preds, int(ground_truth.sum()))
    diff = aucs[0] - aucs[1]
    var = delongcov[0, 0] + delongcov[1, 1] - 2 * delongcov[0, 1]
    if var <= 1e-12:
        return 0.0, 1.0, float(aucs[0]), float(aucs[1])
    z_score = diff / np.sqrt(var)
    return float(z_score), float(2 * norm.sf(abs(z_score))), float(aucs[0]), float(aucs[1])

def calculate_net_benefit(y_true, y_prob, thresholds):
    n = len(y_true)
    nbs = []
    for pt in thresholds:
        if pt >= 1.0:
            nbs.append(0.0)
            continue
        yp = (y_prob >= pt).astype(int)
        tp = np.sum((yp == 1) & (y_true == 1))
        fp = np.sum((yp == 1) & (y_true == 0))
        nbs.append((tp / n) - (fp / n) * (pt / (1.0 - pt)))
    return np.array(nbs)

# ==========================================
# FIGURE 3: 三队列 Rad-score 箱线图 (A-C) + 融合 ML 模型 ROC 对比 (D-E)
# ==========================================
fig3 = plt.figure(figsize=(13.2, 9.6))
gs3_top = gridspec.GridSpec(1, 3, top=0.95, bottom=0.55, wspace=0.28)
gs3_bot = gridspec.GridSpec(1, 2, top=0.45, bottom=0.05, wspace=0.25)

np.random.seed(42)
for col_idx, panel_lbl, scores_sub, y_sub, title_str, p_val in [
    (0, "A", rad_score_train, y_train, "Training Cohort", p_tr),
    (1, "B", rad_score_test, y_test, "Internal Test Cohort", p_te),
    (2, "C", rad_score_ext, y_ext, "External Test Cohort", p_ex)
]:
    ax_b = fig3.add_subplot(gs3_top[0, col_idx])
    style_axis(ax_b)
    add_panel_label(ax_b, panel_lbl, x=-0.16, y=1.08)
    g0, g1 = scores_sub[y_sub == 0], scores_sub[y_sub == 1]
    bp = ax_b.boxplot([g0, g1], positions=[1, 2], widths=0.38, patch_artist=True, showfliers=False,
                      boxprops=dict(linewidth=1.1, edgecolor="#222222"),
                      medianprops=dict(color="#111111", linewidth=1.6),
                      whiskerprops=dict(linewidth=1.1, color="#222222"),
                      capprops=dict(linewidth=1.1, color="#222222"))
    for patch, c in zip(bp["boxes"], ["#457B9D", "#E63946"]):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    for pos, vals, c in [(1, g0, "#1D3557"), (2, g1, "#9B2226")]:
        ax_b.scatter(np.repeat(pos, len(vals)) + np.random.normal(0, 0.05, size=len(vals)),
                     vals, color=c, s=11, alpha=0.48, edgecolors="none", zorder=3)
    y_max, y_min = max(scores_sub.max(), np.percentile(scores_sub, 99)), min(scores_sub.min(), np.percentile(scores_sub, 1))
    y_span = max(y_max - y_min, 1.0)
    bar_y = y_max + y_span * 0.08
    ax_b.plot([1, 1, 2, 2], [bar_y - y_span*0.03, bar_y, bar_y, bar_y - y_span*0.03], lw=1.1, color="#111111")
    ax_b.text(1.5, bar_y + y_span * 0.02, "P < 0.001" if p_val < 0.001 else f"P = {p_val:.3f}",
              ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax_b.set_xlim([0.45, 2.55])
    ax_b.set_ylim([y_min - y_span * 0.06, bar_y + y_span * 0.16])
    ax_b.set_xticks([1, 2])
    ax_b.set_xticklabels([f"Negative\n(n={len(g0)})", f"Positive\n(n={len(g1)})"], fontsize=9.5)
    ax_b.set_ylabel("Rad-score" if col_idx == 0 else "")
    ax_b.set_title(title_str, pad=12)

ml_names_plot = ["Radiomics (Rad-score)"] + list(fused_ml_models.keys())
sci_palette = ["#E63946", "#1D3557", "#2A9D8F", "#F4A261", "#6A4C93", "#457B9D", "#8D99AE", "#B5838D"]

for col_idx, panel_lbl, y_sub, p_dict, title_roc in [
    (0, "D", y_test, internal_probs_dict, f"Fused ML Models ROC: Internal Test (n={len(y_test)})"),
    (1, "E", y_ext, external_probs_dict, f"Fused ML Models ROC: External Test (n={len(y_ext)})")
]:
    ax_r = fig3.add_subplot(gs3_bot[0, col_idx])
    style_axis(ax_r)
    add_panel_label(ax_r, panel_lbl, x=-0.12, y=1.08)
    roc_list = [(m, roc_auc_score(y_sub, p_dict[m]), *roc_curve(y_sub, p_dict[m])[:2]) for m in ml_names_plot]
    roc_sorted = sorted(roc_list, key=lambda x: x[1], reverse=True)

    for idx_m, ((m_name, m_auc, fpr_m, tpr_m), col_m) in enumerate(zip(roc_sorted, sci_palette)):
        lbl_m = "Rad-score" if "Rad-score" in m_name else m_name.replace("Fused_", "")
        ax_r.plot(fpr_m, tpr_m, color=col_m, lw=2.1 if idx_m < 2 else 1.35,
                  linestyle="--" if lbl_m == "Rad-score" else "-", label=f"{lbl_m} (AUC = {m_auc:.3f})")

    ax_r.plot([0, 1], [0, 1], color="#AAAAAA", linestyle=":", lw=1.0)
    ax_r.set_xlim([-0.02, 1.02])
    ax_r.set_ylim([-0.02, 1.02])
    ax_r.set_xlabel("1 - Specificity (False Positive Rate)")
    ax_r.set_ylabel("Sensitivity (True Positive Rate)")
    ax_r.set_title(title_roc, pad=12)
    ax_r.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=7.8, labelspacing=0.25)

    ax_ins = inset_axes(ax_r, width="33%", height="33%", loc="upper left",
                        bbox_to_anchor=(0.14, -0.14, 1.0, 1.0), bbox_transform=ax_r.transAxes)
    for idx_m, ((m_name, m_auc, fpr_m, tpr_m), col_m) in enumerate(zip(roc_sorted, sci_palette)):
        ax_ins.plot(fpr_m, tpr_m, color=col_m, lw=1.9 if idx_m < 2 else 1.25,
                    linestyle="--" if "Rad-score" in m_name else "-")
    ax_ins.set_xlim([-0.01, 0.25])
    ax_ins.set_ylim([0.75, 1.01])
    ax_ins.set_xticks([0.0, 0.1, 0.2])
    ax_ins.set_yticks([0.8, 0.9, 1.0])
    ax_ins.tick_params(labelsize=7.2, pad=2)
    ax_ins.set_facecolor("#FAFAFA")
    mark_inset(ax_r, ax_ins, loc1=1, loc2=3, fc="none", ec="#777777", lw=0.75, ls="--")

save_sci_figure(fig3, data_dir, "Figure3_RadScore_and_Fused_ML_ROC_AllCohorts")
plt.show()

# ==========================================
# FIGURE 4 (论文核心主图): Clinical vs Radiomics vs Combined
# ==========================================
fig4 = plt.figure(figsize=(14.5, 9.2))
gs4 = gridspec.GridSpec(2, 3, hspace=0.38, wspace=0.28)

tri_models = ["Clinical", "Radiomics (Rad-score)", best_fused_name]
tri_short = {"Clinical": "Clinical", "Radiomics (Rad-score)": "Radiomics", best_fused_name: f"Combined ({best_fused_name.replace('Fused_', '')})"}
tri_colors = {"Clinical": "#457B9D", "Radiomics (Rad-score)": "#2A9D8F", best_fused_name: "#E63946"}
tri_ls = {"Clinical": ":", "Radiomics (Rad-score)": "--", best_fused_name: "-"}
thresholds = np.linspace(0.01, 0.95, 95)

for row_i, (y_sub, p_dict, cohort_lbl, n_bins, lbls) in enumerate([
    (y_test, internal_probs_dict, f"Internal Test (n={len(y_test)})", 8, ["A", "B", "C"]),
    (y_ext, external_probs_dict, f"External Test (n={len(y_ext)})", 5, ["D", "E", "F"])
]):
    ax_roc = fig4.add_subplot(gs4[row_i, 0])
    style_axis(ax_roc)
    add_panel_label(ax_roc, lbls[0], x=-0.16, y=1.08)
    for m in tri_models:
        fpr, tpr, _ = roc_curve(y_sub, p_dict[m])
        auc_v = roc_auc_score(y_sub, p_dict[m])
        ax_roc.plot(fpr, tpr, color=tri_colors[m], linestyle=tri_ls[m], lw=2.2, label=f"{tri_short[m]} (AUC={auc_v:.3f})")
    ax_roc.plot([0, 1], [0, 1], color="#AAAAAA", linestyle=":", lw=1.0)
    _, p_c_vs_cb, _, _ = delong_roc_test(y_sub, p_dict[best_fused_name], p_dict["Clinical"])
    p_str = "P < 0.001" if p_c_vs_cb < 0.001 else f"P = {p_c_vs_cb:.3f}"
    ax_roc.text(0.42, 0.34, f"Combined vs Clinical:\nDeLong {p_str}", fontsize=8.2, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#CCCCCC"))
    ax_roc.set_xlim([-0.02, 1.02])
    ax_roc.set_ylim([-0.02, 1.02])
    ax_roc.set_xlabel("1 - Specificity")
    ax_roc.set_ylabel("Sensitivity")
    ax_roc.set_title(f"ROC Curves: {cohort_lbl}", pad=10)
    ax_roc.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=8.0)

    ax_cal = fig4.add_subplot(gs4[row_i, 1])
    style_axis(ax_cal)
    add_panel_label(ax_cal, lbls[1], x=-0.16, y=1.08)
    ax_cal.plot([0, 1], [0, 1], linestyle="--", color="#888888", lw=1.1, label="Ideal")
    for m in tri_models:
        brier_v = brier_score_loss(y_sub, p_dict[m])
        pt_cal, pp_cal = calibration_curve(y_sub, p_dict[m], n_bins=n_bins, strategy="quantile")
        ax_cal.plot(pp_cal, pt_cal, marker="o", markersize=4.5, lw=1.9, color=tri_colors[m], linestyle=tri_ls[m],
                    label=f"{tri_short[m]} (Brier={brier_v:.3f})")
    ax_cal.set_xlim([-0.03, 1.03])
    ax_cal.set_ylim([-0.03, 1.03])
    ax_cal.set_xlabel("Predicted Probability")
    ax_cal.set_ylabel("Observed Fraction")
    ax_cal.set_title(f"Calibration: {cohort_lbl}", pad=10)
    ax_cal.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=7.8)

    ax_dca = fig4.add_subplot(gs4[row_i, 2])
    style_axis(ax_dca)
    add_panel_label(ax_dca, lbls[2], x=-0.16, y=1.08)
    prev = np.mean(y_sub)
    ax_dca.plot(thresholds, prev - (1.0 - prev) * (thresholds / (1.0 - thresholds)), color="#444444", linestyle="--", lw=1.2, label="Treat All")
    ax_dca.plot(thresholds, np.zeros_like(thresholds), color="#999999", linestyle=":", lw=1.2, label="Treat None")
    for m in tri_models:
        ax_dca.plot(thresholds, calculate_net_benefit(y_sub, p_dict[m], thresholds),
                    lw=2.0, color=tri_colors[m], linestyle=tri_ls[m], label=tri_short[m])
    ax_dca.set_xlim([0.0, 0.95])
    ax_dca.set_ylim([-0.05, prev + 0.08])
    ax_dca.set_xlabel("Threshold Probability")
    ax_dca.set_ylabel("Net Benefit")
    ax_dca.set_title(f"Decision Curve: {cohort_lbl}", pad=10)
    ax_dca.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=7.8, ncol=2)

save_sci_figure(fig4, data_dir, "Figure4_Clinical_Radiomics_Combined_Comparison")
plt.show()

# ==========================================
# FIGURE 5: 全部模型两两 DeLong 检验热图（内外部测试）
# ==========================================
def run_delong_and_plot(y_true, probs_dict, cohort_label, fig_base_name, csv_file_name):
    sorted_names = sorted(probs_dict.keys(), key=lambda m: roc_auc_score(y_true, probs_dict[m]), reverse=True)
    n_m = len(sorted_names)
    p_mat, d_mat = np.ones((n_m, n_m)), np.zeros((n_m, n_m))
    records = []
    for i in range(n_m):
        for j in range(n_m):
            m1, m2 = sorted_names[i], sorted_names[j]
            zv, pv, a1, a2 = delong_roc_test(y_true, probs_dict[m1], probs_dict[m2])
            p_mat[i, j], d_mat[i, j] = pv, a1 - a2
            if i < j:
                sig = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "ns"))
                records.append({"Model_1": m1, "Model_2": m2, "AUC_1": round(a1, 4), "AUC_2": round(a2, 4),
                                "Delta_AUC": round(a1 - a2, 4), "Z_stat": round(zv, 4), "P_value": round(pv, 4), "Sig": sig})
    pd.DataFrame(records).to_csv(os.path.join(data_dir, csv_file_name), index=False, encoding="utf-8-sig")

    short_labels = ["Rad-score" if "Rad-score" in m else m for m in sorted_names]
    fig_dl = plt.figure(figsize=(13.0, 5.8))
    gs_dl = gridspec.GridSpec(1, 2, wspace=0.32)

    ax_a = fig_dl.add_subplot(gs_dl[0])
    add_panel_label(ax_a, "A", x=-0.16, y=1.08)
    neg_log_p = -np.log10(np.clip(p_mat, 1e-4, 1.0))
    np.fill_diagonal(neg_log_p, 0.0)
    im_p = ax_a.imshow(neg_log_p, cmap="Blues", vmin=0.0, vmax=2.5, aspect="equal")
    plt.colorbar(im_p, ax=ax_a, fraction=0.046, pad=0.04).set_label("-Log10(P-value)", fontsize=9.5, fontweight="bold")
    ax_a.set_xticks(np.arange(n_m)); ax_a.set_yticks(np.arange(n_m))
    ax_a.set_xticklabels(short_labels, fontsize=8.5, fontweight="bold", rotation=38, ha="right")
    ax_a.set_yticklabels(short_labels, fontsize=8.5, fontweight="bold")
    ax_a.set_title(f"Pairwise DeLong P-values ({cohort_label})", pad=12)
    for i in range(n_m):
        for j in range(n_m):
            if i == j:
                ax_a.text(j, i, "—", ha="center", va="center", fontsize=9, color="#666666")
            else:
                pv = p_mat[i, j]
                ax_a.text(j, i, "<.001" if pv < 0.001 else f"{pv:.3f}", ha="center", va="center", fontsize=7.6,
                          fontweight="bold" if pv < 0.05 else "normal",
                          color="white" if neg_log_p[i, j] > 1.5 else ("#D62828" if pv < 0.05 else "#222222"))

    ax_b = fig_dl.add_subplot(gs_dl[1])
    add_panel_label(ax_b, "B", x=-0.16, y=1.08)
    max_d = max(np.abs(d_mat).max(), 0.02)
    im_d = ax_b.imshow(d_mat, cmap="RdBu_r", vmin=-max_d, vmax=max_d, aspect="equal")
    plt.colorbar(im_d, ax=ax_b, fraction=0.046, pad=0.04).set_label("$\\Delta$AUC (Row - Col)", fontsize=9.5, fontweight="bold")
    ax_b.set_xticks(np.arange(n_m)); ax_b.set_yticks(np.arange(n_m))
    ax_b.set_xticklabels(short_labels, fontsize=8.5, fontweight="bold", rotation=38, ha="right")
    ax_b.set_yticklabels(short_labels, fontsize=8.5, fontweight="bold")
    ax_b.set_title(f"Pairwise $\\Delta$AUC ({cohort_label})", pad=12)
    for i in range(n_m):
        for j in range(n_m):
            dv = d_mat[i, j]
            ax_b.text(j, i, "0.000" if i == j else f"{dv:+.3f}", ha="center", va="center", fontsize=7.6,
                      fontweight="bold" if (i != j and p_mat[i, j] < 0.05) else "normal",
                      color="white" if abs(dv) > max_d * 0.65 else "#111111")

    save_sci_figure(fig_dl, data_dir, fig_base_name)
    plt.show()

run_delong_and_plot(y_test, internal_probs_dict, "Internal Test", "Figure5A_DeLong_Internal_Test", "SCI_DeLong_Internal.csv")
run_delong_and_plot(y_ext, external_probs_dict, "External Test", "Figure5B_DeLong_External_Test", "SCI_DeLong_External.csv")

# ==========================================
# FIGURE 6: 最优融合模型 SHAP 全景可解释性分析（动态特征数 + 尺度标注）
# ==========================================
def extract_binary_shap(model, model_name, X_tr_df, X_ev_df):
    """兼容所有 sklearn 分类器及新旧版 SHAP API，返回 (SHAP 矩阵, 基线值, 输出尺度)"""
    short_type = model_name.replace("Fused_", "")
    if short_type in ["RF", "GB", "ET", "DT"]:
        exp = shap.TreeExplainer(model)
        raw_s = exp.shap_values(X_ev_df)
        ev_arr = np.ravel(exp.expected_value)
        if isinstance(raw_s, list):
            sv_pos = np.asarray(raw_s[1])
            bv = float(ev_arr[1]) if len(ev_arr) >= 2 else float(ev_arr[0])
        elif getattr(raw_s, "ndim", 0) == 3:
            sv_pos = np.asarray(raw_s[:, :, 1])
            bv = float(ev_arr[1]) if len(ev_arr) >= 2 else float(ev_arr[0])
        else:
            sv_pos = np.asarray(raw_s)
            bv = float(ev_arr[0])
        scale_lbl = "Log-odds" if short_type == "GB" else "Probability"
    elif short_type == "LR":
        exp = shap.LinearExplainer(model, X_tr_df)
        sv_pos = np.asarray(exp.shap_values(X_ev_df))
        bv = float(np.ravel(exp.expected_value)[0])
        scale_lbl = "Log-odds"
    else:
        bg = shap.kmeans(X_tr_df, 30)
        exp = shap.KernelExplainer(lambda d: model.predict_proba(d)[:, 1], bg)
        sv_pos = np.asarray(exp.shap_values(X_ev_df, nsamples=100))
        bv = float(np.ravel(exp.expected_value)[0])
        scale_lbl = "Probability"
    return sv_pos, bv, scale_lbl

if SHAP_COHORT == "External_Test":
    X_shap_eval, y_shap_eval, probs_shap_eval = X_fused_ext, y_ext, external_probs_dict[best_fused_name]
    X_clin_eval_raw, shap_cohort_title = X_clin_ext, "External Test"
else:
    X_shap_eval, y_shap_eval, probs_shap_eval = X_fused_test, y_test, internal_probs_dict[best_fused_name]
    X_clin_eval_raw, shap_cohort_title = X_clin_test, "Internal Test"

X_fused_tr_df = pd.DataFrame(X_fused_train, columns=fused_clean_names)
X_fused_ev_df = pd.DataFrame(X_shap_eval, columns=fused_clean_names)

shap_vals, base_val, shap_scale = extract_binary_shap(best_fused_model, best_fused_name, X_fused_tr_df, X_fused_ev_df)
mean_abs_shap = np.abs(shap_vals).mean(axis=0)

shap_imp_df = pd.DataFrame({
    "Rank": np.arange(1, n_fused + 1),
    "Raw_Feature": fused_raw_names,
    "Clean_Feature": fused_clean_names,
    "Mean_Abs_SHAP": mean_abs_shap
}).sort_values(by="Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
shap_imp_df["Rank"] = np.arange(1, n_fused + 1)

print(f"\n================ Table 5: {best_fused_name} 全部 {n_fused} 个融合特征 SHAP 重要性 ({shap_cohort_title}) ================")
print(shap_imp_df[["Rank", "Clean_Feature", "Mean_Abs_SHAP"]].to_string(index=False))
shap_imp_df.to_csv(os.path.join(data_dir, f"Table5_SHAP_{n_fused}Features_{best_fused_name}_{SHAP_COHORT}.csv"), index=False, encoding="utf-8-sig")

fig6 = plt.figure(figsize=(14.0, 10.6))
gs6 = gridspec.GridSpec(2, 2, height_ratios=[1.12, 1.12], width_ratios=[1.50, 1.0], hspace=0.56, wspace=0.36)

order_asc = np.argsort(mean_abs_shap)
names_asc = [fused_clean_names[i] for i in order_asc]
shap_asc = shap_vals[:, order_asc]
X_asc = X_shap_eval[:, order_asc]
mean_asc = mean_abs_shap[order_asc]

# --- Panel A: 全局 SHAP Beeswarm 蜂群图 ---
ax6_a = fig6.add_subplot(gs6[0, 0])
style_axis(ax6_a)
add_panel_label(ax6_a, "A", x=-0.42, y=1.10)

ax6_a.axvline(0, color="#333333", lw=1.0, linestyle="--", zorder=1)
cmap_shap = mpl.colors.LinearSegmentedColormap.from_list("shap_sci", ["#2B5B84", "#9B5DE5", "#E63946"])
np.random.seed(42)

for r_i in range(n_fused):
    sv, fv = shap_asc[:, r_i], X_asc[:, r_i]
    vmin, vmax = np.percentile(fv, 5), np.percentile(fv, 95)
    fn = np.clip((fv - vmin) / (vmax - vmin + 1e-8), 0, 1)
    jitter_y = np.random.normal(0, 0.13, size=len(sv))
    sc = ax6_a.scatter(sv, np.repeat(r_i, len(sv)) + jitter_y,
                       c=fn, cmap=cmap_shap, s=18, alpha=0.85, edgecolors="none", zorder=2)

cbar_s = plt.colorbar(sc, ax=ax6_a, fraction=0.032, pad=0.03, aspect=25)
cbar_s.set_ticks([0, 1]); cbar_s.set_ticklabels(["Low", "High"])
cbar_s.set_label("Feature Value", fontsize=9, fontweight="bold", labelpad=-8)

ax6_a.set_yticks(np.arange(n_fused))
ax6_a.set_yticklabels(names_asc, fontsize=8.8)
ax6_a.set_xlabel(f"SHAP Value ({shap_scale}, {best_fused_name})")
ax6_a.set_title(f"SHAP Beeswarm Plot ({best_fused_name}, {shap_cohort_title})", pad=14)

# --- Panel B: 全局平均绝对 SHAP 重要性柱状图 ---
ax6_b = fig6.add_subplot(gs6[0, 1])
style_axis(ax6_b)
add_panel_label(ax6_b, "B", x=-0.18, y=1.10)

bar_cols_b = ["#E63946" if names_asc[i] in ["Age (years)", "Sex", "Weight (kg)", "Height (cm)", "BMI (kg/m²)"] else "#3D5A80"
              for i in range(n_fused)]
bars_imp = ax6_b.barh(np.arange(n_fused), mean_asc, color=bar_cols_b, height=0.58, edgecolor="#222222", linewidth=0.6)
ax6_b.set_yticks(np.arange(n_fused))
ax6_b.set_yticklabels([f"Rank {n_fused - i}" for i in range(n_fused)], fontsize=9, fontweight="bold")
ax6_b.set_xlabel(f"Mean |SHAP Value| ({shap_scale})")
ax6_b.set_title(f"Global Feature Importance (All {n_fused} Features)", pad=14)
ax6_b.set_xlim([0, mean_asc.max() * 1.28])

for bar, mv in zip(bars_imp, mean_asc):
    ax6_b.text(mv + mean_asc.max() * 0.025, bar.get_y() + bar.get_height() / 2.0, f"{mv:.4f}",
               va="center", ha="left", fontsize=8.5, fontweight="bold", color="#111111")

# --- Panel C: 代表性阳性病例个例瀑布图 ---
ax6_c = fig6.add_subplot(gs6[1, :])
style_axis(ax6_c)
add_panel_label(ax6_c, "C", x=-0.18, y=1.16)

pos_eval_indices = np.where(y_shap_eval == 1)[0]
sample_i = pos_eval_indices[int(np.argmax(probs_shap_eval[pos_eval_indices]))]
s_shap = shap_vals[sample_i]
s_val_std = X_shap_eval[sample_i]

wf_ord = np.argsort(np.abs(s_shap))[::-1]
wf_names = []
for i in wf_ord:
    raw_n = fused_raw_names[i]
    clean_n = fused_clean_names[i]
    if raw_n in selected_clinical_cols:
        raw_clin_val = X_clin_eval_raw.iloc[sample_i][raw_n]
        wf_names.append(f"{clean_n} = {raw_clin_val:.1f}")
    else:
        wf_names.append(f"{clean_n} (z={s_val_std[i]:+.2f})")

wf_vals = s_shap[wf_ord]
cum_v = np.concatenate([[base_val], base_val + np.cumsum(wf_vals)])
y_wf = np.arange(n_fused)[::-1]
span_wf = max(cum_v.max() - cum_v.min(), 0.15)

for k in range(n_fused):
    st, dv = cum_v[k], wf_vals[k]
    ax6_c.barh(y_wf[k], dv, left=st, height=0.56, color="#E63946" if dv >= 0 else "#2B5B84", edgecolor="#222222", linewidth=0.6)
    if k < n_fused - 1:
        ax6_c.plot([cum_v[k+1], cum_v[k+1]], [y_wf[k]-0.28, y_wf[k+1]+0.28], color="#888888", linestyle=":", lw=0.9)
    txt_x = (st + dv + span_wf * 0.015) if dv >= 0 else (st + dv - span_wf * 0.015)
    ax6_c.text(txt_x, y_wf[k], f"{dv:+.3f}", va="center", ha="left" if dv >= 0 else "right", fontsize=8.5, fontweight="bold")

ax6_c.axvline(base_val, color="#555555", linestyle="--", lw=1.1, label=f"Base Value E[f(X)] = {base_val:.3f}")
ax6_c.axvline(cum_v[-1], color="#111111", linestyle="-", lw=1.3, label=f"Final Output f(x) = {cum_v[-1]:.3f}")
ax6_c.set_xlim([cum_v.min() - span_wf * 0.14, cum_v.max() + span_wf * 0.16])
ax6_c.set_ylim([-0.65, n_fused - 0.25])
ax6_c.set_yticks(y_wf)
ax6_c.set_yticklabels(wf_names, fontsize=8.8)
ax6_c.set_xlabel(f"Model Output ({shap_scale}, {best_fused_name})")
ax6_c.set_title(f"Individual {n_fused}-Feature SHAP Waterfall Explanation (Representative Positive Case, {shap_cohort_title})", pad=28)
ax6_c.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=8.8)

save_sci_figure(fig6, data_dir, f"Figure6_SHAP_{n_fused}Features_{best_fused_name}_{SHAP_COHORT}")
plt.show()