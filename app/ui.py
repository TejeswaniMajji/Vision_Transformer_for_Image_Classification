from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

# Match the port you pass to uvicorn (8001 if 8000 is already taken on your PC).
_DEFAULT_API = os.environ.get("VIT_API_URL", "http://127.0.0.1:8001")

st.set_page_config(
    page_title="CIFAR-100 ViT Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {background: rgba(127,127,127,0.08); padding: 0.6rem; border-radius: 0.6rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def _base_url(raw: str) -> str:
    return raw.strip().rstrip("/")


def _safe_json_response(resp: requests.Response) -> dict:
    """Parse JSON or show why it failed (HTML/empty body from wrong service on port)."""
    if not resp.ok:
        return {"http_status": resp.status_code, "body_preview": resp.text[:800]}
    if not (resp.content or "").strip():
        return {"http_status": resp.status_code, "note": "empty response body"}
    try:
        data = resp.json()
        if isinstance(data, dict):
            return data
        return {"parsed": data}
    except ValueError:
        return {
            "http_status": resp.status_code,
            "note": "not JSON — often another app on this port or HTML error page",
            "content_type": resp.headers.get("Content-Type", ""),
            "body_preview": resp.text[:800],
        }


def _init_state() -> None:
    if "health_root" not in st.session_state:
        st.session_state.health_root = None
    if "health_status" not in st.session_state:
        st.session_state.health_status = None
    if "health_error" not in st.session_state:
        st.session_state.health_error = None
    if "predict_payload" not in st.session_state:
        st.session_state.predict_payload = None
    if "predict_error" not in st.session_state:
        st.session_state.predict_error = None


_init_state()

st.sidebar.header("Backend")
API_RAW = st.sidebar.text_input("API URL (must match uvicorn --port)", value=_DEFAULT_API)
API_URL = _base_url(API_RAW)
st.sidebar.markdown(f"[Open API docs]({API_URL}/docs)")

st.sidebar.header("Inference")
TOP_K = st.sidebar.slider("Top-K Predictions", min_value=1, max_value=10, value=5)

with st.sidebar.expander("Connection help"):
    st.markdown(
        """
        - If `GET /` does not show `vit-cifar100-inference`, you are hitting another service.
        - On Windows, run API on `8001`: `run.ps1 api8001`.
        - Keep the sidebar API URL and uvicorn port identical.
        """
    )

st.title("CIFAR-100 ViT Classifier")
st.caption("Portfolio-ready demo UI for Vision Transformer inference through FastAPI.")

left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.subheader("Input")
    uploaded = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg"],
        help="Use a clear photo-like image for best results.",
    )
    if uploaded is not None:
        st.image(uploaded, caption=uploaded.name, use_container_width=True)

    c1, c2 = st.columns(2)
    check_health_clicked = c1.button("Check API Health")
    predict_clicked = c2.button("Predict", type="primary")

if check_health_clicked:
    try:
        r_root = requests.get(f"{API_URL}/", timeout=10)
        r_health = requests.get(f"{API_URL}/health", timeout=10)
        st.session_state.health_root = _safe_json_response(r_root)
        st.session_state.health_status = _safe_json_response(r_health)
        st.session_state.health_error = None
    except requests.RequestException as exc:
        st.session_state.health_error = str(exc)

if predict_clicked:
    st.session_state.predict_payload = None
    st.session_state.predict_error = None

    if uploaded is None:
        st.session_state.predict_error = "Please upload an image first."
    else:
        files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
        params = {"top_k": TOP_K}
        try:
            with st.spinner("Calling FastAPI for predictions..."):
                response = requests.post(f"{API_URL}/predict", files=files, params=params, timeout=120)
                response.raise_for_status()
            try:
                payload = response.json()
            except ValueError:
                st.session_state.predict_error = (
                    "Predict returned non-JSON. Body preview: " + response.text[:500]
                )
            else:
                st.session_state.predict_payload = payload
        except requests.HTTPError as exc:
            r = exc.response
            detail = r.text[:800] if r is not None else ""
            st.session_state.predict_error = (
                f"Prediction failed: HTTP {r.status_code if r else '?'} — {exc}. Body: {detail}"
            )
            if r is not None and r.status_code == 404:
                st.session_state.predict_error += (
                    " 404 with `detail: Not Found` usually means another app is running on this port."
                )
        except requests.RequestException as exc:
            st.session_state.predict_error = f"Prediction failed: {exc}"

with right_col:
    st.subheader("System Status")
    if st.session_state.health_error:
        st.error(f"Health check failed: {st.session_state.health_error}")
    elif st.session_state.health_status is not None:
        root_payload = st.session_state.health_root or {}
        health_payload = st.session_state.health_status or {}
        service_name = root_payload.get("service")
        model_loaded = bool(health_payload.get("model_loaded", False))
        model_source = health_payload.get("model_source")

        if service_name == "vit-cifar100-inference":
            st.success("Connected to the correct inference API service.")
        else:
            st.warning("API responded, but service identity does not match this project.")

        if model_loaded:
            st.success(f"Model loaded successfully ({model_source or 'local'}).")
        else:
            st.warning("Model not loaded yet. Check `MODEL_PATH` or fallback settings.")

        with st.expander("Technical details (debug)"):
            st.caption("GET /")
            st.json(root_payload)
            st.caption("GET /health")
            st.json(health_payload)
    else:
        st.info("Run **Check API Health** to validate backend connectivity.")

    st.subheader("Predictions")
    if st.session_state.predict_error:
        st.error(st.session_state.predict_error)
    elif st.session_state.predict_payload:
        predictions = st.session_state.predict_payload.get("predictions", [])
        if predictions:
            top1 = predictions[0]
            runner_up = predictions[1] if len(predictions) > 1 else None
            m1, m2 = st.columns(2)
            m1.metric("Top-1 Label", str(top1.get("label", "N/A")))
            m2.metric("Top-1 Confidence", f"{float(top1.get('score', 0.0)):.2%}")
            if runner_up is not None:
                st.caption(
                    f"Runner-up: **{runner_up.get('label', 'N/A')}** "
                    f"({float(runner_up.get('score', 0.0)):.2%})"
                )

            df = pd.DataFrame(predictions)
            df["score"] = df["score"].astype(float)
            st.bar_chart(df.set_index("label")["score"])
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.warning("No predictions were returned by the backend.")
    else:
        st.info("Upload an image and click **Predict** to see Top-K probabilities.")
