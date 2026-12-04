"""
OSCAR+ processing secondary_products module
===========================================
This module contains functions to calculate secondary products from the L2_AR_MF dataset

Functions
---------
- calculate_secondary_products:
    Calculate secondary products from the L2_AR_MF dataset
- calculate_upwelling_SWT:
    Find upwelling using shallow water theory
- calculate_secondary_products_on_curvlinear :
    calculate secondary products from a dataset using geographical coordinates
"""

import xarray as xr
import numpy as np
from oscarplus.tools.utils import get_resolution, align_with_track
from oscarplus.tools import calc
from numpy import sin, deg2rad
from pyproj import CRS, Transformer


def __drop_rotated_components(DS):
    """
    Drop the rotated components from the dataset

    Parameters
    ----------
    DS : ``xarray.DataSet``
        Dataset from which to drop the rotated components.
    """
    if "CurrentU_rot" and "CurrentV_rot" in DS:
        DS = DS.drop(
            [
                "CurrentU_rot",
                "CurrentV_rot",
            ]
        )
    if "EarthRelativeWindU_rot" and "EarthRelativeWindV_rot" in DS:
        DS = DS.drop(
            [
                "EarthRelativeWindU_rot",
                "EarthRelativeWindV_rot",
            ]
        )


def calculate_secondary_products(
        DS, resolution=None, angle_adjustment=True, spatially_varying_f=False
        ):
    """
    Calculate secondary products from the L2_AR_MF dataset

    Parameters
    ----------
    DS : ``xarray.DataSet``
        Dataset for which to calculate the secondary products.
        Must contain the following coordinates: 'latitude', 'longitude'
        and the following variables: 'CurrentU', 'CurrentV'.
        Optional variables to calculate secondary products:
        'EarthRelativeWindU', 'EarthRelativeWindV'.
    resolution : ``int``
        Integer, containing the resolution of the data in meters.
        Default is None.
        If None, DS must contain the Resolution attribute formatted as "YYYxYYYm".
    angle_adjustment : ``bool``
        Boolean, indicating whether to rotate the current and wind vectors to align with the track.
        Default is True.
    spatially_varying_f : ``bool``
        Boolean, indicating whether to use a spatially varying Coriolis parameter.
        Default is False.
    """
    def calculate_secondary_product(product):
        if resolution is None or resolution == 0:
            raise ValueError("Resolution cannot be 0 or None")
        # Calculate the divergence
        if "CurrentU_rot" in DS:
            DS[f"Current{product}"] = calc.wrap_numpy_2D_vector_calc(
                DS["CurrentU_rot"], DS["CurrentV_rot"], product
            ) / float(
                resolution
            )  # Divide by resolution to convert to 1/s
        if "EarthRelativeWindU_rot" in DS:
            DS[f"EarthRelativeWind{product}"] = calc.wrap_numpy_2D_vector_calc(
                DS["EarthRelativeWindU_rot"],
                DS["EarthRelativeWindV_rot"],
                product,
            ) / float(resolution)

    def calculate_secondary_product_div_by_f(product):
        calculate_secondary_product(product)
        if f"Current{product}" in DS:
            DS[f"Current{product}"] = DS[f"Current{product}"] / f
        if f"EarthRelativeWind{product}" in DS:
            DS[f"EarthRelativeWind{product}"] = DS[f"EarthRelativeWind{product}"] / f

    if resolution is None:
        resolution = get_resolution(DS)
    if angle_adjustment:
        align_with_track(DS)
    else:
        DS["CurrentU_rot"] = DS["CurrentU"]
        DS["CurrentV_rot"] = DS["CurrentV"]
    if spatially_varying_f:
        f = (
            2
            * 7.2921e-5
            * sin(deg2rad(DS["latitude"]))  # coriolis frequency
        )
    else:
        f = (
            2
            * 7.2921e-5
            * sin(
                deg2rad((DS["latitude"].max() + DS["latitude"].min()) / 2)
            )  # take an average of the latitudes
        )  # coriolis frequency

    calculate_secondary_product_div_by_f("Divergence")
    calculate_secondary_product_div_by_f("Curl")
    calculate_secondary_product_div_by_f("ShearRate")
    calculate_secondary_product_div_by_f("StrainRate")
    calculate_secondary_product("KineticEnergyDensity")
    calculate_secondary_product("Enstrophy")

    __drop_rotated_components(DS)


def calculate_upwelling_SWT(DS, depth):
    """
    Find upwelling using shallow water theory

    Parameters
    ----------
    DS : ``xarray.DataSet``
        Dataset with coordinates: 'latitude', 'longitude'
        and variables: 'CurrentU_rot', 'CurrentV_rot'
    depth : ``xarray.DataArray``
        Depth data. Coordinates: 'latitude', 'longitude'
        Must increase with depth
    """
    # Interpolate depth to DS using longitude and latitude
    interpolated_depth = depth.interp(
        latitude=DS.latitude, longitude=DS.longitude, method="linear"
    )
    align_with_track(DS)
    hU = interpolated_depth * DS["CurrentU_rot"]
    hV = interpolated_depth * DS["CurrentV_rot"]
    DS["CurrentW"] = -calc.wrap_numpy_2D_vector_calc(
        hU, hV, "Divergence"
    ) / get_resolution(DS)
    __drop_rotated_components(DS)


def calculate_secondary_products_on_curvlinear(
    DS
):
    """
    Calculate secondary products from a dataset.

    Derivatives are calculated using the actual geographical coordinates
    of the grid, accounting for non-uniform and spatially varying spacing.

    Parameters
    ----------
    DS : xarray.Dataset
        Must contain latitude, longitude, CurrentU and CurrentV.

    Returns
    -------
    xarray.Dataset
        Dataset with Divergence /f and Curl / f
    """
    assert DS["CurrentU"].dims[-2:] == DS["latitude"].dims, "Lat, Lon must be the last 2 dims"

    lat_values = np.asarray(DS["latitude"].values, dtype=float)
    lon_values = np.asarray(DS["longitude"].values, dtype=float)

    # Local azimuthal equidistant projection
    lat0 = np.nanmean(lat_values)
    lon0 = np.nanmean(lon_values)

    local_crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} "
        "+datum=WGS84 +units=m +no_defs"
    )

    transformer = Transformer.from_crs(
        "EPSG:4326",
        local_crs,
        always_xy=True,
    )

    x, y = transformer.transform(lon_values, lat_values)

    # Array axis -1: x / column direction
    # Array axis -2: y / row direction

    dx_di = np.gradient(x, axis=1)
    dx_dj = np.gradient(x, axis=0)

    dy_di = np.gradient(y, axis=1)
    dy_dj = np.gradient(y, axis=0)

    # Jacobian determinant
    J = dx_di * dy_dj - dx_dj * dy_di

    # Avoid division by zero at degenerate grid cells
    J = np.where(np.abs(J) > 1e-10, J, np.nan)

    def geographical_derivatives(da):

        values = np.asarray(da.values, dtype=float)

        # Derivatives along the two array axes
        dA_di = np.gradient(values, axis=-1)
        dA_dj = np.gradient(values, axis=-2)

        # Transform derivatives into physical x/y coordinates
        dA_dx = (
            dA_di * dy_dj - dA_dj * dy_di
        ) / J

        dA_dy = (
            dA_dj * dx_di - dA_di * dx_dj
        ) / J

        return dA_dx, dA_dy

    def calculate_products(U, V):

        dU_dx, dU_dy = geographical_derivatives(U)
        dV_dx, dV_dy = geographical_derivatives(V)

        div = dU_dx + dV_dy

        cur = dV_dx - dU_dy

        return div, cur

    f = (
        2 * 7.2921e-5
        * np.sin(np.deg2rad(DS["latitude"]))
    )

    def add_products(selection):
        U_name = f"{selection}U"
        V_name = f"{selection}V"

        divergence, curl = calculate_products(
            DS[U_name],
            DS[V_name],
        )

        for product, values in [
            ("Divergence", divergence),
            ("Curl", curl),
        ]:

            name = f"{selection}{product}"

            DS[name] = xr.DataArray(
                values,
                dims=DS[U_name].dims,
                coords=DS[U_name].coords,
            )

            DS[name] = DS[name] / f

    add_products("Current")

    return DS