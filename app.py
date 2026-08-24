from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components


st.set_page_config(
    page_title="2D CIS SF TCAD Dashboard - CESL",
    page_icon="⚡",
    layout="wide",
)


DATA_PATH = Path("data/metrics_mock.csv")
CIS_3D_HTML_PATH = Path("data/components/cis_pixel_3d.html")
SF_3D_HTML_PATH = Path("data/components/sf_nmos_3d.html")
SF_2D_HTML_PATH = Path("data/components/sf_nmos_2d.html")


LIMITS = {
    "Vth_min": 0.40,
    "Vth_max": 0.65,
    "Ioff_max": 0.030,
    "DIBL_max": 90.0,
    "SS_max": 85.0,
    "Cfd_eff_max": 1.85,
    "Emax_max": 2.10,
}


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def percent_change(candidate_value: float, baseline_value: float) -> float:
    return (candidate_value / baseline_value - 1.0) * 100.0


def build_constraint_table(row: pd.Series) -> pd.DataFrame:
    rows = [
        {
            "Metric": "VTH",
            "Value": row["Vth_V"],
            "Limit": f"{LIMITS['Vth_min']:.2f}–{LIMITS['Vth_max']:.2f} V",
            "Status": "PASS"
            if LIMITS["Vth_min"] <= row["Vth_V"] <= LIMITS["Vth_max"]
            else "FAIL",
        },
        {
            "Metric": "Ioff",
            "Value": row["Ioff_Aum"],
            "Limit": f"≤ {LIMITS['Ioff_max']:.3f} A/µm",
            "Status": "PASS"
            if row["Ioff_Aum"] <= LIMITS["Ioff_max"]
            else "FAIL",
        },
        {
            "Metric": "DIBL",
            "Value": row["DIBL_mVV"],
            "Limit": f"≤ {LIMITS['DIBL_max']:.0f} mV/V",
            "Status": "PASS"
            if row["DIBL_mVV"] <= LIMITS["DIBL_max"]
            else "FAIL",
        },
        {
            "Metric": "SS",
            "Value": row["SS_mVdec"],
            "Limit": f"≤ {LIMITS['SS_max']:.0f} mV/dec",
            "Status": "PASS"
            if row["SS_mVdec"] <= LIMITS["SS_max"]
            else "FAIL",
        },
        {
            "Metric": "CFD,eff",
            "Value": row["Cfd_eff_fFum"],
            "Limit": f"≤ {LIMITS['Cfd_eff_max']:.2f} fF/µm",
            "Status": "PASS"
            if row["Cfd_eff_fFum"] <= LIMITS["Cfd_eff_max"]
            else "FAIL",
        },
        {
            "Metric": "Emax",
            "Value": row["Emax_MVcm"],
            "Limit": f"≤ {LIMITS['Emax_max']:.2f} MV/cm",
            "Status": "PASS"
            if row["Emax_MVcm"] <= LIMITS["Emax_max"]
            else "FAIL",
        },
    ]

    return pd.DataFrame(rows)


def create_mock_transfer_curves(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """
    Dashboard layout test only.
    Replace with Sentaurus SDevice Id-Vg / gm extraction CSV later.
    """
    vg_values = np.linspace(0.0, 1.2, 121)
    curve_rows = []

    for _, row in metrics_df.iterrows():
        vth = row["Vth_V"]
        gm_target = row["gmop_uSum"]
        vg_op = row["Vgop_V"]
        subthreshold_slope = row["SS_mVdec"] / 1000.0

        beta = gm_target / max(2.0 * (vg_op - vth), 0.05)

        id_sub = 1e-6 * np.power(
            10.0,
            (vg_values - vth) / max(subthreshold_slope, 0.03),
        )

        overdrive = np.maximum(vg_values - vth, 0.0)
        id_strong = beta * overdrive**2

        id_values = np.maximum(id_sub, id_strong)
        id_values = np.maximum(id_values, 1e-12)

        gm_values = np.gradient(id_values, vg_values)
        gm_id_values = gm_values / id_values

        for vg, id_value, gm_value, gm_id_value in zip(
            vg_values,
            id_values,
            gm_values,
            gm_id_values,
        ):
            curve_rows.append(
                {
                    "run_id": row["run_id"],
                    "stage": row["stage"],
                    "Vg_V": vg,
                    "Id_uAum": id_value,
                    "gm_uSum": gm_value,
                    "gmId_Vinv": gm_id_value,
                }
            )

    return pd.DataFrame(curve_rows)





# ============================================================
# Data loading
# ============================================================
df = load_data(DATA_PATH)
baseline = df.loc[df["stage"] == "Baseline"].iloc[0]
curve_df = create_mock_transfer_curves(df)


# ============================================================
# 1. 4T CIS system-level view
# ============================================================
st.markdown("## 4T CIS Pixel: 3D System View")

if CIS_3D_HTML_PATH.exists():
    components.html(
        CIS_3D_HTML_PATH.read_text(encoding="utf-8"),
        height=700,
        scrolling=False,
    )
else:
    st.info(
        "전체 4T CIS 3D viewer를 찾을 수 없습니다: "
        "`data/components/cis_pixel_3d.html`"
    )


# ============================================================
# 2. SF NMOS device-level view
# ============================================================
st.markdown("## Why Optimize the Source Follower NMOS?")

st.info(
    "4T CIS pixel에서 Floating Diffusion(FD)는 photodiode charge를 전압으로 변환하고, "
    "Source Follower(SF) NMOS는 이 FD 전압을 source output을 통해 column readout으로 전달합니다. "
    "따라서 SF NMOS는 높은 gm, gm/ID, ASF 및 유효 이동도(μeff)를 목표로 하되, "
    "VTH, Ioff, DIBL, SS, CFD,eff, Emax constraint를 함께 만족하도록 최적화해야 합니다."
)

st.markdown("## SF NMOS: 3D Device-Level View")

if SF_3D_HTML_PATH.exists():
    components.html(
        SF_3D_HTML_PATH.read_text(encoding="utf-8"),
        height=680,
        scrolling=False,
    )
else:
    st.warning(
        "SF NMOS 전용 3D viewer를 찾을 수 없습니다. "
        "`data/components/sf_nmos_3d.html` 위치를 확인하세요."
    )


# ============================================================
# 3. Optimization objective and strategy
# ============================================================
st.markdown("## Optimization Objective and Design Strategy")

objective_left, objective_right = st.columns(2)

with objective_left:
    st.markdown(
        """
### SF NMOS 최적화 목표

4T CIS에서 SF NMOS는 FD의 작은 전압 변화를 column readout으로 전달하는 핵심 소자입니다.

- **gm 향상:** FD 전압 변화에 대한 output response 향상
- **gm/ID 향상:** 제한된 bias current에서 transconductance 효율 향상
- **ASF 향상:** FD voltage-to-source voltage 전달 손실 감소
- **μeff 향상:** channel electron transport 개선
- **CFD,eff 제한:** conversion-gain 관련 capacitance 증가 방지
"""
    )

with objective_right:
    st.markdown(
        """
### 반드시 만족할 Constraint

구동 성능만 높이면 leakage, short-channel effect, drain-side high field가 악화될 수 있습니다.

- **VTH:** bias point 및 variation 관리
- **Ioff:** dark signal 및 leakage-related noise 관리
- **DIBL / SS:** electrostatic control 및 short-channel effect 확인
- **Emax:** drain-side field concentration 및 reliability risk 확인
- **CFD,eff:** FD capacitance 증가에 따른 conversion-gain 손실 확인
"""
    )


st.markdown("## Why This Optimization Sequence?")

st.info(
    "모든 변수를 동시에 변경하면 원인과 결과를 분리하기 어렵습니다. 따라서 본 dashboard는 "
    "① Retrograde well → ② Minimum asymmetric halo → ③ Tensile CESL 순서로 최적화합니다. "
    "각 단계의 도핑·전계·응력 변화가 SF NMOS 특성에 미치는 영향을 독립적으로 검증하기 위한 순서입니다."
)

strategy_df = pd.DataFrame(
    [
        {
            "Step": "1. Retrograde well",
            "Primary control": "Surface doping / buried p-type peak",
            "Expected device effect": "Surface scattering 완화 및 depletion control 조정",
            "Primary metrics": "μeff, gm, VTH, DIBL, Ioff",
            "Potential trade-off": "VTH shift, well-dose 과다 시 mobility 저하 가능성",
        },
        {
            "Step": "2. Asymmetric halo",
            "Primary control": "Source/drain lateral doping profile",
            "Expected device effect": "Source-side barrier 유지 및 drain-field coupling 조절",
            "Primary metrics": "DIBL, Ioff, SS, Emax",
            "Potential trade-off": "Halo 과다 시 scattering 증가 및 Emax 증가 가능성",
        },
        {
            "Step": "3. Tensile CESL",
            "Primary control": "Channel longitudinal stress σxx",
            "Expected device effect": "Electron mobility enhancement",
            "Primary metrics": "σxx, μeff, gm, gm/ID, ASF",
            "Potential trade-off": "Stress transfer saturation, process-induced variation",
        },
    ]
)

st.dataframe(strategy_df, use_container_width=True, hide_index=True)


# ============================================================
# 4. Physical cause-and-effect chain
# ============================================================
st.markdown("## Physical Cause-and-Effect Chain")

cause_effect_df = pd.DataFrame(
    [
        {
            "Optimization variable": "Retrograde well",
            "Structure / process change": "Surface doping 감소, buried p-type peak 형성",
            "Physical mechanism": "Surface Coulomb scattering 및 depletion width 변화",
            "Electrical metrics to verify": "μeff, gm, VTH, DIBL, Ioff",
            "CIS-level meaning": "SF signal transfer와 leakage의 trade-off",
        },
        {
            "Optimization variable": "Asymmetric halo",
            "Structure / process change": "Source-side halo 우세, drain-side halo 최소화",
            "Physical mechanism": "Channel barrier 및 drain-field coupling 조절",
            "Electrical metrics to verify": "DIBL, SS, Ioff, Emax",
            "CIS-level meaning": "Off-state leakage와 high-field risk 관리",
        },
        {
            "Optimization variable": "Tensile CESL",
            "Structure / process change": "Channel longitudinal stress σxx 증가",
            "Physical mechanism": "Electron transport 및 scattering condition 변화",
            "Electrical metrics to verify": "μeff, gm, gm/ID, ASF",
            "CIS-level meaning": "Readout response와 bias-current efficiency 향상 가능성",
        },
    ]
)

st.dataframe(cause_effect_df, use_container_width=True, hide_index=True)

st.caption(
    "주의: 위 표의 ‘향상 가능성’은 설계 가설입니다. 실제 결론은 동일한 Vd, Vb, "
    "temperature 및 extraction condition에서 실행한 Sentaurus TCAD 결과로 확인해야 합니다."
)


# ============================================================
# 5. Optimization flow
# ============================================================
st.markdown("## Recommended TCAD Optimization Flow")

flow_df = pd.DataFrame(
    [
        {
            "Order": "0",
            "Simulation stage": "Baseline calibration",
            "Sweep variable": "없음",
            "Fixed condition": "Reference SF NMOS structure",
            "Primary evaluation": "Id–Vg, VTH, SS, DIBL",
            "Gate condition": "Baseline extraction 및 mesh/model sanity check 완료",
        },
        {
            "Order": "1",
            "Simulation stage": "Retrograde optimization",
            "Sweep variable": "Retrograde dose / energy",
            "Fixed condition": "Halo = off, CESL = off",
            "Primary evaluation": "VTH, μeff, gm, Ioff",
            "Gate condition": "VTH 및 Ioff constraint 만족 후보 확보",
        },
        {
            "Order": "2",
            "Simulation stage": "Asymmetric halo optimization",
            "Sweep variable": "Source/drain halo dose ratio",
            "Fixed condition": "Selected retrograde condition, CESL = off",
            "Primary evaluation": "DIBL, SS, Ioff, Emax",
            "Gate condition": "SCE 및 Emax constraint 만족 후보 확보",
        },
        {
            "Order": "3",
            "Simulation stage": "Tensile CESL optimization",
            "Sweep variable": "CESL stress / thickness",
            "Fixed condition": "Selected retrograde + halo condition",
            "Primary evaluation": "σxx, μeff, gm, gm/ID, ASF",
            "Gate condition": "Drive-metric 개선과 all-constraint PASS",
        },
        {
            "Order": "4",
            "Simulation stage": "Pareto candidate selection",
            "Sweep variable": "Selected process window",
            "Fixed condition": "Comparable bias and temperature",
            "Primary evaluation": "All metrics",
            "Gate condition": "Final candidate 및 process feasibility review",
        },
    ]
)

st.dataframe(flow_df, use_container_width=True, hide_index=True)


# ============================================================
# 6. Dashboard
# ============================================================
st.title("2D CIS Source Follower TCAD Dashboard")

st.warning(
    "MODE: MOCK / CONCEPT VALIDATION — 현재 값은 대시보드 기능 검증용 가상 데이터이며 "
    "실제 Sentaurus TCAD 결과가 아닙니다."
)

st.sidebar.header("Simulation Selection")

candidate_run_ids = df.loc[df["stage"] != "Baseline", "run_id"].tolist()

run_id = st.sidebar.selectbox(
    "비교할 Candidate 선택",
    options=candidate_run_ids,
    index=min(1, len(candidate_run_ids) - 1),
)

candidate = df.loc[df["run_id"] == run_id].iloc[0]

st.sidebar.markdown("---")
st.sidebar.subheader("Selected Condition")
st.sidebar.write(f"**Run ID:** {candidate['run_id']}")
st.sidebar.write(f"**Stage:** {candidate['stage']}")
st.sidebar.write(
    f"**CESL stress / thickness:** "
    f"{candidate['cesl_stress_GPa']:.2f} GPa / "
    f"{candidate['cesl_thickness_nm']:.0f} nm"
)
st.sidebar.write(
    f"**Channel σxx:** {candidate['sigma_xx_channel_GPa']:.2f} GPa"
)
st.sidebar.write(
    f"**Vd / Vb / T:** {candidate['Vd_V']:.2f} V / "
    f"{candidate['Vb_V']:.2f} V / {candidate['T_K']:.0f} K"
)
st.sidebar.write(f"**Description:** {candidate['description']}")

st.subheader(f"Baseline B00 vs Candidate {candidate['run_id']}")

metrics = [
    ("gm @ operating point", "gmop_uSum", "µS/µm"),
    ("gm / ID", "gmId_Vinv", "V⁻¹"),
    ("ASF", "Asf", ""),
    ("μeff", "mu_eff_cm2Vs", "cm²/V·s"),
    ("ID @ operating point", "Idop_uAum", "µA/µm"),
]

columns = st.columns(5)

for column, (label, key, unit) in zip(columns, metrics):
    value = candidate[key]
    delta = percent_change(value, baseline[key])

    column.metric(
        label=label,
        value=f"{value:.3g} {unit}",
        delta=f"{delta:+.1f}% vs baseline",
    )

st.markdown("## Constraint Check")

constraint_df = build_constraint_table(candidate)

if (constraint_df["Status"] == "PASS").all():
    st.success("선택된 구조는 현재 설정된 모든 constraint를 만족합니다.")
else:
    failed = ", ".join(
        constraint_df.loc[
            constraint_df["Status"] == "FAIL",
            "Metric",
        ].tolist()
    )
    st.error(f"현재 설정 constraint 미충족 항목: {failed}")

st.dataframe(constraint_df, use_container_width=True, hide_index=True)

st.markdown("## Baseline Comparison")

comparison_metrics = [
    ("gmop_uSum", "gm @ operating point [µS/µm]"),
    ("gmId_Vinv", "gm/ID [V⁻¹]"),
    ("Asf", "ASF"),
    ("mu_eff_cm2Vs", "μeff [cm²/V·s]"),
    ("Idop_uAum", "ID @ operating point [µA/µm]"),
    ("CG_proxy", "Conversion gain proxy"),
    ("Vth_V", "VTH [V]"),
    ("Ioff_Aum", "Ioff [A/µm]"),
    ("DIBL_mVV", "DIBL [mV/V]"),
    ("SS_mVdec", "SS [mV/dec]"),
    ("Cfd_eff_fFum", "CFD,eff [fF/µm]"),
    ("Emax_MVcm", "Emax [MV/cm]"),
]

comparison_rows = []

for key, label in comparison_metrics:
    base_value = baseline[key]
    candidate_value = candidate[key]

    comparison_rows.append(
        {
            "Metric": label,
            "Baseline": base_value,
            "Candidate": candidate_value,
            "Change [%]": percent_change(candidate_value, base_value),
        }
    )

comparison_df = pd.DataFrame(comparison_rows)
st.dataframe(comparison_df, use_container_width=True, hide_index=True)

st.markdown("## CESL Stress Sweep and Pareto Views")

left_column, right_column = st.columns(2)

with left_column:
    cesl_df = df.sort_values("cesl_stress_GPa")

    fig_cesl = px.line(
        cesl_df,
        x="cesl_stress_GPa",
        y="gmop_uSum",
        markers=True,
        text="run_id",
        title="CESL Stress Sweep: gm at Operating Point",
        labels={
            "cesl_stress_GPa": "CESL intrinsic tensile stress [GPa]",
            "gmop_uSum": "gm [µS/µm]",
        },
    )

    fig_cesl.add_scatter(
        x=[candidate["cesl_stress_GPa"]],
        y=[candidate["gmop_uSum"]],
        mode="markers",
        marker={"size": 16, "color": "red"},
        name="Selected candidate",
    )

    st.plotly_chart(fig_cesl, use_container_width=True)

with right_column:
    fig_pareto = px.scatter(
        df,
        x="gmId_Vinv",
        y="Asf",
        color="stage",
        hover_name="run_id",
        text="run_id",
        size="gmop_uSum",
        title="Pareto View: gm/ID vs ASF",
        labels={
            "gmId_Vinv": "gm/ID [V⁻¹]",
            "Asf": "Source Follower Gain, ASF",
            "gmop_uSum": "gm [µS/µm]",
        },
        hover_data=[
            "cesl_stress_GPa",
            "sigma_xx_channel_GPa",
            "Ioff_Aum",
            "DIBL_mVV",
            "Emax_MVcm",
        ],
    )

    st.plotly_chart(fig_pareto, use_container_width=True)

st.markdown("## CESL Stress Transfer Check")

stress_left, stress_right = st.columns(2)

with stress_left:
    fig_stress_transfer = px.scatter(
        df,
        x="cesl_stress_GPa",
        y="sigma_xx_channel_GPa",
        color="stage",
        text="run_id",
        title="CESL Stress → Channel Longitudinal Stress",
        labels={
            "cesl_stress_GPa": "CESL intrinsic tensile stress [GPa]",
            "sigma_xx_channel_GPa": "Channel σxx [GPa]",
        },
    )
    st.plotly_chart(fig_stress_transfer, use_container_width=True)

with stress_right:
    fig_mobility = px.scatter(
        df,
        x="sigma_xx_channel_GPa",
        y="mu_eff_cm2Vs",
        color="stage",
        text="run_id",
        title="Channel Stress → Effective Mobility",
        labels={
            "sigma_xx_channel_GPa": "Channel σxx [GPa]",
            "mu_eff_cm2Vs": "μeff [cm²/V·s]",
        },
    )
    st.plotly_chart(fig_mobility, use_container_width=True)

st.markdown("## Physical Interpretation Template")

st.info(
    "• Retrograde well → channel surface doping 감소 및 buried peak 형성 → "
    "Coulomb scattering 완화와 depletion control 변화 → μeff, gm, DIBL, Ioff 변화 확인\n\n"
    "• Minimum asymmetric halo → residual short-channel effect 보정 → "
    "DIBL/Ioff 개선 여부와 Emax 증가 여부 확인\n\n"
    "• Tensile CESL → channel longitudinal stress σxx 전달 → "
    "band structure 및 scattering 조건 변화 → μeff, gm, gm/ID, ASF 변화 확인\n\n"
    "실제 연구 결론은 동일한 바이어스 조건과 Sentaurus stress-on/stress-off "
    "결과를 비교한 뒤에만 작성합니다."
)

# ============================================================
# 7. 2D SF NMOS structure viewer
# ============================================================
st.markdown("## 2D CIS SF Structure View")

st.caption(
    "Conceptual device viewer only — not Sentaurus TDR output. "
    "선택한 candidate의 retrograde, halo, CESL, channel stress 조건을 반영합니다. "
    "실제 SProcess/SDE/SDevice 결과가 확보되면 material, net-doping, "
    "stress-tensor, electric-field contour 및 current-density 결과로 교체합니다."
)

if SF_2D_HTML_PATH.exists():
    sf_2d_html = SF_2D_HTML_PATH.read_text(encoding="utf-8")

    halo_ratio = 0.0
    if candidate["halo_source_cm2"] > 0:
        halo_ratio = candidate["halo_drain_cm2"] / candidate["halo_source_cm2"]

    viewer_data = {
        "run_id": str(candidate["run_id"]),
        "stage": str(candidate["stage"]),
        "description": str(candidate["description"]),
        "retro_dose_cm2": float(candidate["retro_dose_cm2"]),
        "retro_energy_keV": float(candidate["retro_energy_keV"]),
        "halo_source_cm2": float(candidate["halo_source_cm2"]),
        "halo_drain_cm2": float(candidate["halo_drain_cm2"]),
        "halo_ratio": float(halo_ratio),
        "cesl_stress_GPa": float(candidate["cesl_stress_GPa"]),
        "cesl_thickness_nm": float(candidate["cesl_thickness_nm"]),
        "sigma_xx_channel_GPa": float(candidate["sigma_xx_channel_GPa"]),
        "Emax_MVcm": float(candidate["Emax_MVcm"]),
    }

    viewer_data_json = json.dumps(viewer_data, ensure_ascii=False)

    sf_2d_html = sf_2d_html.replace(
        "const VIEWER_DATA = __VIEWER_DATA__;",
        f"const VIEWER_DATA = {viewer_data_json};",
    )

    components.html(
        sf_2d_html,
        height=700,
        scrolling=False,
    )
else:
    st.warning(
        "2D SF NMOS HTML viewer를 찾을 수 없습니다. "
        "`data/components/sf_nmos_2d.html` 위치를 확인하세요."
    )



st.markdown("## Transfer Curves: Mock Id–Vg / gm–Vg / gm/ID–Vg")

st.caption(
    "주의: 아래 곡선은 현재 CSV 요약 지표로 생성한 가상 곡선입니다. "
    "실제 Sentaurus SDevice Id–Vg 결과가 확보되면 추출된 curve CSV로 교체해야 합니다."
)

selected_curve_ids = st.multiselect(
    "표시할 Run 선택",
    options=df["run_id"].tolist(),
    default=["B00", candidate["run_id"]],
)

selected_curves = curve_df[curve_df["run_id"].isin(selected_curve_ids)]

curve_left, curve_right = st.columns(2)

with curve_left:
    fig_idvg = px.line(
        selected_curves,
        x="Vg_V",
        y="Id_uAum",
        color="run_id",
        line_dash="stage",
        title="Id–Vg (Log Scale)",
        labels={
            "Vg_V": "Vg [V]",
            "Id_uAum": "Id [µA/µm]",
            "run_id": "Run ID",
        },
        log_y=True,
    )
    st.plotly_chart(fig_idvg, use_container_width=True)

with curve_right:
    fig_gmvg = px.line(
        selected_curves,
        x="Vg_V",
        y="gm_uSum",
        color="run_id",
        line_dash="stage",
        title="gm–Vg",
        labels={
            "Vg_V": "Vg [V]",
            "gm_uSum": "gm [µS/µm]",
            "run_id": "Run ID",
        },
    )
    st.plotly_chart(fig_gmvg, use_container_width=True)

fig_gmid = px.line(
    selected_curves,
    x="Vg_V",
    y="gmId_Vinv",
    color="run_id",
    line_dash="stage",
    title="gm/ID–Vg",
    labels={
        "Vg_V": "Vg [V]",
        "gmId_Vinv": "gm/ID [V⁻¹]",
        "run_id": "Run ID",
    },
)

fig_gmid.update_yaxes(range=[0, 80])
st.plotly_chart(fig_gmid, use_container_width=True)

with st.expander("Raw Mock Data 보기"):
    st.dataframe(df, use_container_width=True, hide_index=True)