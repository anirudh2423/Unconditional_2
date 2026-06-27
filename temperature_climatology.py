"""Linear temperature climatology used for anomaly-target experiments."""

import numpy as np


FEATURE_NAMES = (
    "intercept",
    "topo_norm",
    "svf",
    "csza",
    "lat_norm",
    "lon_norm",
    "doy_sin",
    "doy_cos",
    "hour_sin",
    "hour_cos",
    "lat_doy_sin",
    "lat_doy_cos",
    "lon_doy_sin",
    "lon_doy_cos",
    "topo_doy_sin",
    "topo_doy_cos",
    "csza_lat",
    "csza_topo",
)


def build_climatology_features(topo_norm, svf, csza, lat_lon_time):
    """Return feature stack with shape (n_features, H, W)."""
    lat_norm, lon_norm, doy_sin, doy_cos, hour_sin, hour_cos = lat_lon_time
    ones = np.ones_like(topo_norm, dtype=np.float32)
    features = np.stack(
        [
            ones,
            topo_norm,
            svf,
            csza,
            lat_norm,
            lon_norm,
            doy_sin,
            doy_cos,
            hour_sin,
            hour_cos,
            lat_norm * doy_sin,
            lat_norm * doy_cos,
            lon_norm * doy_sin,
            lon_norm * doy_cos,
            topo_norm * doy_sin,
            topo_norm * doy_cos,
            csza * lat_norm,
            csza * topo_norm,
        ],
        axis=0,
    )
    return np.nan_to_num(features.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def predict_linear_climatology(feature_stack, beta):
    """Predict temperature climatology in Kelvin from a feature stack."""
    return np.einsum("c,chw->hw", beta.astype(np.float32), feature_stack).astype(np.float32)
