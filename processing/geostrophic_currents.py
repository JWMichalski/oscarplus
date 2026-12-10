"""
OSCAR+ processing module for geostrophic currents.
===========================================
Calculates geostrophic currents from sea surface height.

Functions
---------
- calculate_geostrophic_currents:
    Calculate geostrophic currents from sea surface height.
- add_geostrophic_currents_to_dataset:
    Add geostrophic currents to an xarray dataset.
"""
import numpy as np
import xarray as xr
from seastar.utils.tools import currentUV2VelDir

def calculate_geostrophic_currents(ssh, lon,lat):
    """
    Calculate geostrophic currents from sea surface height.

    Parameters
    ----------
    ssh : ``xarray.DataArray``
        Sea surface height data.
    lon : ``numpy.ndarray``
        Longitude values.
    lat : ``numpy.ndarray``
        Latitude values.

    Returns
    -------
    u : ``numpy.ndarray``
        Zonal component of geostrophic current.
    v : ``numpy.ndarray``
        Meridional component of geostrophic current.
    """
    G = 9.81  # m/s^2
    OMEGA = 7.2921e-5  # rad/s
    R_EARTH = 6.371e6  # m

    # local tangent-plane coordinates in metres
    lat0 = np.deg2rad(lat.mean())
    x = R_EARTH * np.cos(lat0) * np.deg2rad(lon - lon.mean())
    y = R_EARTH * np.deg2rad(lat - lat.mean())

    x_a, x_b = np.gradient(x, axis=0), np.gradient(x, axis=1)
    y_a, y_b = np.gradient(y, axis=0), np.gradient(y, axis=1)
    J = x_a * y_b - x_b * y_a

    eta = ssh.values
    e_a = np.gradient(eta, axis=1)
    e_b = np.gradient(eta, axis=2)

    # chain rule: solve [e_a, e_b] = [[x_a, y_a],[x_b, y_b]] [e_x, e_y]
    e_x = (e_a * y_b - e_b * y_a) / J
    e_y = (e_b * x_a - e_a * x_b) / J

    f = 2 * OMEGA * np.sin(np.deg2rad(lat))
    u = -G / f * e_y
    v =  G / f * e_x

    return u, v

def add_geostrophic_currents_to_dataset(ds, ssh_name="baseline_ssh"):
    """
    Add geostrophic currents to an xarray dataset.
    
    Parameters
    ----------
    ds : ``xarray.Dataset``
        Input dataset containing sea surface height.
    ssh_name : str, optional
        Name of the sea surface height variable in the dataset. Default is "baseline_ssh".
    """

    ssh = ds[ssh_name].transpose("time", "CrossRange", "GroundRange")
    lon = ds["longitude"].load().values.astype("float64")
    lat = ds["latitude"].load().values.astype("float64")

    u, v = calculate_geostrophic_currents(ssh, lon, lat)

    coords = ssh.coords
    dims = ssh.dims
    ds["GeostrophicCurrentU"] = xr.DataArray(u, dims=dims, coords=coords, attrs={"units": "m/s"})
    ds["GeostrophicCurrentV"] = xr.DataArray(v, dims=dims, coords=coords, attrs={"units": "m/s"})
    cvel, cdir = currentUV2VelDir(u, v)
    ds["GeostrophicCurrentVelocity"] = xr.DataArray(cvel, dims=dims, coords=coords, attrs={"units": "m/s"})
    ds["GeostrophicCurrentDirection"] = xr.DataArray(cdir, dims=dims, coords=coords, attrs={"units": "degrees"})