"""Streamlit Demo for DS300 ViFoodRec Personalized Hybrid Food Recommender."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.collaborative_filtering import ItemCF
from src.hybrid import compute_hybrid_score, preference_score_from_rating
from src.metrics import deterministic_tie_key
from src.nutrition import NutritionScorer
from src.utils import load_config, load_processed_data, resolve_path

GOAL_LABELS_VI = {
    "low_calories": "Giảm calories (Ít năng lượng)",
    "high_protein": "Tăng protein (Giàu đạm)",
    "high_fiber": "Tăng chất xơ (Giàu fiber)",
    "low_sugar": "Giảm đường (Ít sugar)",
    "balanced_mix": "Cân bằng tổng hợp (5 thuộc tính)",
}

st.set_page_config(
    page_title="DS300 – Hệ Khuyến Nghị Món Ăn Việt Nam",
    page_icon="🍜",
    layout="wide",
)


@st.cache_resource
def load_core_system():
    """Load config, Train+Validation history, official refit Item-CF, and NutritionScorer."""
    cfg = load_config(PROJECT_ROOT)
    data = load_processed_data(cfg, PROJECT_ROOT, include_test=False)
    foods_df = data["foods"].sort_values("food_id").reset_index(drop=True)
    refit_df = (
        pd.concat([data["train"], data["validation"]], ignore_index=True)
        .sort_values(["user_id", "food_id"])
        .reset_index(drop=True)
    )

    with open(resolve_path("models/final_model_config.json", PROJECT_ROOT), "r", encoding="utf-8") as f:
        final_cfg = json.load(f)

    model = ItemCF(**final_cfg["official_preference_params"]).fit(refit_df)
    nutr_scorer = NutritionScorer(
        final_cfg["official_nutrition_goals"],
        method=final_cfg["official_nutrition_method"],
    ).fit(foods_df)
    nutr_scores_df = nutr_scorer.score_all_goals().set_index("food_id")
    seen_by_user = refit_df.groupby("user_id")["food_id"].apply(set).to_dict()
    return cfg, final_cfg, foods_df, refit_df, model, nutr_scorer, nutr_scores_df, seen_by_user


@st.cache_data
def predict_unseen_for_user(user_id: int):
    """Predict official Item-CF scores on all catalog items unseen in user's Train+Val history."""
    cfg, _, foods_df, _, model, _, nutr_scores_df, seen_by_user = load_core_system()
    seen = seen_by_user.get(int(user_id), set())
    unseen_foods = foods_df[~foods_df["food_id"].isin(seen)].copy().reset_index(drop=True)

    pairs = pd.DataFrame({
        "user_id": np.full(len(unseen_foods), int(user_id), dtype=np.int64),
        "food_id": unseen_foods["food_id"].to_numpy(dtype=np.int64),
    })
    preds, fb_mask = model.predict_with_diagnostics(pairs)
    unseen_foods["pred_rating"] = np.clip(preds, 0.0, 5.0)
    unseen_foods["pref_score"] = preference_score_from_rating(preds)
    unseen_foods["used_fallback"] = fb_mask

    tie_seed = int(cfg["evaluation"]["tie_break_seed"])
    unseen_foods["_tie"] = [
        deterministic_tie_key(int(user_id), int(fid), seed=tie_seed)
        for fid in unseen_foods["food_id"].to_numpy()
    ]

    for g in nutr_scores_df.columns:
        if g not in ("dish_name", "energy_flag"):
            unseen_foods[f"nutr_{g}"] = unseen_foods["food_id"].map(nutr_scores_df[g]).to_numpy()

    return unseen_foods


@st.cache_data
def load_experiment_tables():
    """Load saved official experimental CSV tables."""
    tdir = resolve_path("results/tables", PROJECT_ROOT)
    return {
        "val_test": pd.read_csv(tdir / "11_validation_test_comparison.csv"),
        "hybrid_test": pd.read_csv(tdir / "11_hybrid_test_comparison.csv"),
        "pc_comp": pd.read_csv(tdir / "12_real_synthetic_comparison.csv"),
    }


def rank_candidates(cand_df: pd.DataFrame, goal: str, alpha: float, top_k: int) -> pd.DataFrame:
    """Rank full_unseen candidates deterministically by H = alpha*P + (1-alpha)*N."""
    work = cand_df.copy()
    work["nutr_score"] = work[f"nutr_{goal}"]
    work["hybrid_score"] = compute_hybrid_score(work["pref_score"], work["nutr_score"], alpha)
    work["pref_contrib"] = float(alpha) * work["pref_score"]
    work["nutr_contrib"] = (1.0 - float(alpha)) * work["nutr_score"]
    work = work.sort_values(
        by=["hybrid_score", "_tie", "food_id"],
        ascending=[False, True, True],
        kind="mergesort",
    ).head(top_k).reset_index(drop=True)
    work["rank"] = np.arange(1, len(work) + 1)
    return work


# --- Khởi tạo hệ thống ---
cfg, final_cfg, foods_df, refit_df, model, nutr_scorer, nutr_scores_df, seen_by_user = load_core_system()
DEFAULT_ALPHA = float(final_cfg["official_hybrid_alpha"])
GOALS = list(final_cfg["official_nutrition_goals"].keys())
USER_IDS = sorted(refit_df["user_id"].unique().tolist())

if "alpha_slider" not in st.session_state:
    st.session_state["alpha_slider"] = DEFAULT_ALPHA


def _reset_alpha():
    st.session_state["alpha_slider"] = DEFAULT_ALPHA


st.title("🍜 Hệ Khuyến Nghị Món Ăn Việt Nam Cá Nhân Hóa")
st.caption("Đồ án môn học DS300 – Kết hợp Sở thích Người dùng (Item-CF) và Mục tiêu Dinh dưỡng (Percentile Rank)")

tab_rec, tab_exp, tab_data = st.tabs([
    "🍽️ Gợi ý món ăn",
    "📊 Kết quả thực nghiệm",
    "📚 Dữ liệu & Phương pháp",
])

# ==============================================================================
# TAB 1: GỢI Ý MÓN ĂN
# ==============================================================================
with tab_rec:
    with st.sidebar:
        st.header("Thiết lập gợi ý")
        selected_user = st.selectbox("1. Chọn User ID", USER_IDS, index=0)
        selected_goal = st.selectbox(
            "2. Mục tiêu dinh dưỡng",
            GOALS,
            index=GOALS.index("balanced_mix"),
            format_func=lambda g: GOAL_LABELS_VI.get(g, g),
        )
        alpha = st.slider(
            "3. Hệ số α (0 = Chỉ dinh dưỡng, 1 = Chỉ sở thích)",
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            key="alpha_slider",
        )
        top_k = st.radio("4. Số lượng món (Top-K)", [5, 10, 20], index=1, horizontal=True)
        st.button(f"Đặt lại mặc định (α = {DEFAULT_ALPHA:.2f})", on_click=_reset_alpha)

        st.info(
            f"**Ý nghĩa hệ số α:** Giá trị mặc định được chọn trên Validation là **α = {DEFAULT_ALPHA:.2f}**. "
            "α là trọng số tuyến tính trong công thức $H = \\alpha P + (1 - \\alpha) N$ (không phải tỷ lệ ảnh hưởng trực tiếp lên thứ hạng do độ phân tán của $N$ lớn hơn $P$)."
        )

    cand_df = predict_unseen_for_user(selected_user)
    top_hyb = rank_candidates(cand_df, selected_goal, alpha, top_k)
    top_pref = rank_candidates(cand_df, selected_goal, 1.0, top_k)
    top_nutr = rank_candidates(cand_df, selected_goal, 0.0, top_k)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("User ID", f"#{selected_user}")
    c2.metric("Mục tiêu", GOAL_LABELS_VI[selected_goal].split(" (")[0])
    c3.metric("Hệ số α", f"{alpha:.2f}")
    c4.metric("Ứng viên chưa tương tác", f"{len(cand_df):,} / {len(foods_df):,}")

    st.caption(
        "Điểm dinh dưỡng thể hiện mức độ phù hợp tương đối của món ăn với mục tiêu đã chọn, dựa trên các thuộc tính hiện có trong bộ dữ liệu. "
        "Danh sách dưới đây được sinh trên tập món chưa tương tác (`full_unseen`) trong lịch sử huấn luyện của người dùng."
    )

    st.subheader(f"So sánh nhanh Top-{top_k} theo 3 chế độ đề xuất")
    summary_modes = []
    for label, df_m in [
        ("Preference-only (α = 1.0)", top_pref),
        (f"Hybrid (α = {alpha:.2f})", top_hyb),
        ("Nutrition-only (α = 0.0)", top_nutr),
    ]:
        summary_modes.append({
            "Chế độ": label,
            f"Mean P@{top_k}": round(float(df_m["pref_score"].mean()), 4),
            f"Mean N@{top_k}": round(float(df_m["nutr_score"].mean()), 4),
            "Calories TB": round(float(df_m["calories"].mean()), 1),
            "Protein TB": round(float(df_m["protein"].mean()), 1),
            "Fiber TB": round(float(df_m["fiber"].mean()), 1),
            "Sugar TB": round(float(df_m["sugar"].mean()), 1),
            "Fat TB": round(float(df_m["fat"].mean()), 1),
        })
    st.dataframe(pd.DataFrame(summary_modes), width="stretch", hide_index=True)

    col_tbl, col_fig = st.columns([1.45, 1.0])
    with col_tbl:
        st.subheader(f"Danh sách Top-{top_k} món ăn đề xuất")
        disp_cols = pd.DataFrame({
            "Hạng": top_hyb["rank"],
            "Tên món": top_hyb["dish_name"],
            "Loại món": top_hyb["dish_type"],
            "Rating dự đoán": top_hyb["pred_rating"].round(2),
            "P": top_hyb["pref_score"].round(3),
            "N": top_hyb["nutr_score"].round(3),
            "Hybrid (H)": top_hyb["hybrid_score"].round(3),
            "Cal": top_hyb["calories"].astype(int),
            "Prot": top_hyb["protein"].astype(int),
            "Fiber": top_hyb["fiber"].astype(int),
            "Sugar": top_hyb["sugar"].astype(int),
            "Fat": top_hyb["fat"].astype(int),
        })
        st.dataframe(disp_cols, width="stretch", hide_index=True)

    with col_fig:
        st.subheader("Đóng góp thành phần αP và (1 - α)N")
        fig, ax = plt.subplots(figsize=(5.5, max(3.6, top_k * 0.36)))
        y_labels = [f"#{r} {n[:22]}" for r, n in zip(top_hyb["rank"], top_hyb["dish_name"])]
        y_pos = np.arange(len(y_labels))
        ax.barh(y_pos, top_hyb["pref_contrib"], label=f"α·P (α={alpha:.2f})", color="#4C72B0")
        ax.barh(y_pos, top_hyb["nutr_contrib"], left=top_hyb["pref_contrib"], label="(1-α)·N", color="#55A868")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Hybrid Score H")
        ax.legend(fontsize=8, loc="lower right")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Chi tiết món ăn và giải thích điểm")
    for _, row in top_hyb.iterrows():
        with st.expander(f"#{int(row['rank'])} — {row['dish_name']} (H = {row['hybrid_score']:.3f} | P = {row['pref_score']:.3f} | N = {row['nutr_score']:.3f})"):
            flag_txt = "Có cờ `energy_flag` ($4P+9F+4S > \\text{calories}$)" if bool(row["energy_flag"]) else "Không có cờ bất nhất năng lượng"
            st.markdown(f"**Loại món:** {row['dish_type']} | **Khẩu phần:** {row['serving_size']} | **Thời gian nấu:** {row['cooking_time']} phút | **Kiểm tra năng lượng:** {flag_txt}")
            st.markdown(f"**Nguyên liệu:** {row['ingredients']}")
            st.markdown(f"**Cách chế biến:** {row['cooking_method']}")
            exp_info = nutr_scorer.explain(int(row["food_id"]), selected_goal)
            st.markdown("**Phân rã thành phần Nutrition Score (Percentile Rank):**")
            st.dataframe(pd.DataFrame(exp_info["breakdown"]).round(4), width="stretch", hide_index=True)

    with st.expander(f"Lịch sử món đánh giá cao của User #{selected_user} (Train + Validation)"):
        hist_u = (
            refit_df[refit_df["user_id"] == selected_user]
            .sort_values(["rating", "food_id"], ascending=[False, True])
            .head(8)
            .merge(foods_df[["food_id", "dish_name", "dish_type", "calories", "protein"]], on="food_id", how="left")
        )
        st.dataframe(hist_u[["food_id", "dish_name", "dish_type", "rating", "calories", "protein"]], width="stretch", hide_index=True)

# ==============================================================================
# TAB 2: KẾT QUẢ THỰC NGHIỆM
# ==============================================================================
with tab_exp:
    tables = load_experiment_tables()
    fdir = resolve_path("results/figures", PROJECT_ROOT)

    st.header("1. So sánh các mô hình Preference (Validation và Test)")
    st.markdown(
        "- **Lựa chọn trên Validation:** Item-CF đạt `NDCG@10 = 0,30702` và `RMSE = 1,58086`, dẫn đầu trong năm mô hình Preference.\n"
        "- **Đánh giá trên Test:** Item-CF tiếp tục đạt `NDCG@10` cao nhất trong năm mô hình Preference (`0,28586`, `RMSE = 1,58927`). "
        "Tuy nhiên, khoảng tin cậy 95% của chênh lệch so với `Global Mean` (`[-0,0192; +0,0627]`) và `Random seed=42` (`[-0,0402; +0,0359]`) đều chứa `0`, "
        "nên chưa đủ bằng chứng để khẳng định ưu thế về chất lượng xếp hạng. Về dự đoán rating, `Global Mean` đạt `RMSE` thấp nhất (`1,58305`)."
    )
    col_v, col_t = st.columns(2)
    with col_v:
        st.markdown("**So sánh Validation và Test (NDCG@10 và RMSE)**")
        st.dataframe(tables["val_test"].round(5), width="stretch", hide_index=True)
    with col_t:
        st.image(str(fdir / "11_test_preference_comparison.png"), caption="Validation vs Test NDCG@10 và Test RMSE")

    st.divider()
    st.header("2. Đánh đổi giữa sở thích và dinh dưỡng trong Hybrid")
    st.markdown(
        f"- **Hệ số kết hợp:** Hệ số **α = {DEFAULT_ALPHA:.2f}** được lựa chọn trên tập Validation theo tiêu chí $J(\\alpha) = 0,5 R_P(\\alpha) + 0,5 G_N(\\alpha)$ và giữ cố định khi đánh giá trên Test.\n"
        "- **Kết quả trên Test:** Hybrid nâng `Mean Nutrition Score@10` từ `0,49850` lên `0,92902` (`CI 95%: [+0,4221; +0,4389]`). "
        "Do độ phân tán của $N$ lớn hơn $P$, tại `α = 0,2` Hybrid hành xử sát `Nutrition-only` (`0,92928`) và đạt `NDCG@10` trung bình `0,27988` (thấp hơn `Preference-only = 0,28586` và `Nutrition-only = 0,28388`, khoảng tin cậy chênh lệch chứa `0`)."
    )
    goal_filter = st.selectbox(
        "Lọc kết quả Hybrid trên Test theo mục tiêu",
        ["Tất cả"] + GOALS,
        format_func=lambda g: "Tất cả 5 mục tiêu và trung bình" if g == "Tất cả" else GOAL_LABELS_VI[g],
    )
    ht_df = tables["hybrid_test"]
    if goal_filter != "Tất cả":
        ht_df = ht_df[ht_df["Goal"] == goal_filter]
    st.dataframe(ht_df.round(5), width="stretch", hide_index=True)

    c_h1, c_h2 = st.columns(2)
    with c_h1:
        st.image(str(fdir / "10_hybrid_tradeoff.png"), caption="Validation: Đường cong đánh đổi và hàm mục tiêu J(α)")
    with c_h2:
        st.image(str(fdir / "11_test_hybrid_comparison.png"), caption="Test: Preference-only, Hybrid (α = 0,2) và Nutrition-only")

    st.divider()
    st.header("3. Khả năng khai thác tín hiệu sở thích (Positive Control – Synthetic Test)")
    st.markdown(
        "- Thí nghiệm Positive Control thay thế rating bằng cấu trúc 4×4 nhóm sở thích vòng tròn (bảo toàn cặp tương tác và phân phối biên rating Train), sử dụng nguyên cấu hình chính thức của `Item-CF`, `User-CF` và `Biased SVD`.\n"
        "- Trên dữ liệu tổng hợp, cả ba mô hình đều giảm mạnh `RMSE` (`1,58 → 0,42–0,68`) và đạt `NDCG@10` trong khoảng `0,997–1,000`, trong khi `Global Mean` và `Bias Baseline` không cải thiện. "
        "Kết quả này hỗ trợ giả thuyết tín hiệu sở thích yếu trên ViFoodRec, nhưng không khẳng định đó là nguyên nhân duy nhất."
    )
    c_p1, c_p2 = st.columns([1.15, 1.0])
    with c_p1:
        st.dataframe(tables["pc_comp"].round(5), width="stretch", hide_index=True)
    with c_p2:
        st.image(str(fdir / "12_positive_control_comparison.png"), caption="So sánh cải thiện so với Global Mean: ViFoodRec và Positive Control")

# ==============================================================================
# TAB 3: DỮ LIỆU & PHƯƠNG PHÁP
# ==============================================================================
with tab_data:
    fdir = resolve_path("results/figures", PROJECT_ROOT)
    st.header("Tổng quan Dữ liệu và Phương pháp Nghiên cứu")

    st.info(
        "**Pipeline tổng thể:** `ViFoodRec (4.000 món, 182.631 tương tác)` → "
        "`Item-CF (Preference Score P)` + `Percentile Rank (Nutrition Score N)` → "
        "`Weighted Hybrid H = αP + (1 - α)N` → `Danh sách Top-K`"
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Bộ dữ liệu ViFoodRec")
        st.markdown(
            "- **Quy mô sau làm sạch:** `101` người dùng, `4.000` món ăn, `182.631` tương tác hợp lệ (đã loại 47 bản ghi mồ côi `foodId=4000`, giữ `16.503` tương tác `rating = 0.0`), mật độ `45,21%`.\n"
            "- **Chia tập 70/15/15 theo từng User (`seed=42`, bảo toàn nhóm công thức trùng):** Train `127.840`, Validation `27.392`, Test `27.399`.\n"
            "- **Tín hiệu tương tác:** Phân phối 11 mức rating gần đều, trung vị `2,5` ở toàn bộ user; độ phân tán trung bình và tương quan user–user trên Train nằm sát mức đối chứng xáo trộn ngẫu nhiên."
        )
    with c2:
        st.subheader("2. Phương pháp và Giao thức")
        st.markdown(
            "- **Preference Model (Item-CF):** Pearson co-rated, Weighted Average (`positive_only=True`), `k = 120`, `min_overlap = 5`, chuẩn hóa $P(u,i) = \\text{clip}(\\hat{r}_{ui}, 0, 5)/5$.\n"
            "- **Nutrition Score:** Chuẩn hóa Percentile Rank (empirical midrank) trên 5 thuộc tính (`calories`, `fat`, `fiber`, `sugar`, `protein`) theo 5 mục tiêu giả lập.\n"
            "- **Giao thức đánh giá:** Offline đánh giá trên `held_out_rated` (`rating >= 4.0`, `NDCG@10` chính, `RMSE` cho dự đoán rating); Demo sinh gợi ý thực tế trên `full_unseen`."
        )

    st.subheader("3. Phạm vi và giới hạn dữ liệu dinh dưỡng")
    st.markdown(
        "Các giá trị dinh dưỡng được sử dụng theo thông tin có sẵn trong catalog. "
        "Kết quả `Nutrition Score` phản ánh mức độ phù hợp tương đối theo tiêu chí chấm điểm của nghiên cứu. "
        "Trong catalog hiện tại, cơ sở đo lường khẩu phần chưa được xác định rõ và `2.032 / 4.000` món (`50,80%`) có năng lượng ước tính $4P + 9F + 4S$ lớn hơn giá trị `calories` ghi nhận."
    )

    c_e1, c_e2 = st.columns(2)
    with c_e1:
        st.image(str(fdir / "01_eda_interactions.png"), caption="Phân phối rating và mật độ tương tác")
    with c_e2:
        st.image(str(fdir / "01_eda_nutrition_content.png"), caption="Phân phối thuộc tính dinh dưỡng và kiểm tra nhất quán năng lượng")
