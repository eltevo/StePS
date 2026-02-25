#!/usr/bin/env python3


import os
import sys
# adding ../Utils/ to the system path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'Utils'))
from os.path import exists
import argparse
import numpy as np
import h5py
import time
from scipy.special import erf
from nbodykit.lab import HDFCatalog, ConvolvedFFTPower, ArrayCatalog, FKPCatalog
from inputoutput import Load_params_from_HDF5_snap
from pds_zoom import pds_group, stereo_to_quat, quat_to_stereo, quat_mul


_VERSION="v0.0.2.0"
_YEAR="2025-2026"
_AUTHOR="Gabor Racz"
_DESCRIPTION="StePS Power Spectrum Estimator based on the FKP method for spherical and cylindrical zoom-in simulations."

#Setting up the units of distance and time
UNIT_T=47.14829951063323 #Unit time in Gy
UNIT_V=20.738652969925447 #Unit velocity in km/s
UNIT_D=3.0856775814671917e24#=1Mpc Unit distance in cm

def particle_displacements(data_coords, glass_coords, period=None):
    """Return matched particle displacements, using the nearest cylindrical z image."""
    data_coords = np.asarray(data_coords, dtype=np.float64)
    glass_coords = np.asarray(glass_coords, dtype=np.float64)
    if data_coords.shape != glass_coords.shape or data_coords.ndim != 2 or data_coords.shape[1] != 3:
        raise ValueError("Data and glass coordinates must have matching (N, 3) shapes.")
    if not len(data_coords):
        raise ValueError("Cannot calculate a displacement from an empty particle selection.")
    displacement = data_coords - glass_coords
    if period is not None:
        displacement[:, 2] -= period * np.round(displacement[:, 2] / period)
    return displacement


def get_mean_displacement(data_coords, glass_coords, mean_particle_separation, period=None):
    """
    Calculate the mean displacement between data and glass coordinates.
    Parameters:
     - data_coords : np.ndarray
        The 3D coordinates of the data particles.
     - glass_coords : np.ndarray
        The 3D coordinates of the glass particles.
     - mean_particle_separation : float
        The mean particle separation in the simulation, used for normalization.
    Returns:
     - mean_disp : float
        The mean displacement between data and glass coordinates, in the units of mean particle separation.
    """
    displacement = np.linalg.norm(particle_displacements(data_coords, glass_coords, period), axis=1)
    
    # Calculate the mean displacement
    mean_disp = np.double(np.mean(displacement)) / mean_particle_separation
    return mean_disp


def recenter_positions(positions, bulk_shift, period=None, z_origin=0.0):
    """Translate the selection back to the glass frame, preserving periodic z."""
    shifted = positions - bulk_shift
    if period is not None:
        shifted = np.stack((shifted[:, 0], shifted[:, 1],
                            (shifted[:, 2] - z_origin) % period + z_origin), axis=1)
    return shifted


def validate_bin_options(parser, args, radii):
    if not np.all(np.isfinite(radii)) or np.any(radii <= 0):
        parser.error("Radial bin radii must be finite and positive.")
    if len(radii) > 1 and np.any(np.diff(radii) >= 0):
        parser.error("Radial bin radii must be strictly decreasing (outermost first).")
    if args.k_transitions is not None:
        transitions = np.asarray(args.k_transitions)
        if len(transitions) != len(radii) - 1:
            parser.error("--k_transitions requires exactly one value between each pair of radial bins.")
        if (not np.all(np.isfinite(transitions)) or np.any(transitions <= 0)
                or np.any(np.diff(transitions) <= 0)):
            parser.error("--k_transitions must be finite, positive, and strictly increasing.")
        if len(transitions) and transitions[0] <= np.pi / radii[0]:
            parser.error("The first transition must exceed the minimum wavenumber pi / outer radius.")

def match_pds_images(data_coords, glass_coords, R_curv):
    """
    Finds the images of the data particles in the Poincare dodecahedral space that are the closest
    to the corresponding glass particles. Particles that crossed a face of the fundamental domain
    are mapped back next to their glass counterpart.
    Parameters:
     - data_coords : np.ndarray
        The 3D (stereographic) coordinates of the data particles.
     - glass_coords : np.ndarray
        The 3D (stereographic) coordinates of the glass particles.
     - R_curv : float
        The curvature radius of the PDS in Mpc.
    Returns:
     - new_coords : np.ndarray
        The data coordinates, with the wrapped particles replaced by their closest images.
     - wrapped : np.ndarray
        Boolean mask of the particles that were wrapped.
    """
    group = pds_group()  # group[0] is the identity
    q_data = stereo_to_quat(np.asarray(data_coords, dtype=np.double), R_curv)
    q_glass = stereo_to_quat(np.asarray(glass_coords, dtype=np.double), R_curv)
    best = np.zeros(len(q_data), dtype=int)
    best_dot = np.sum(q_data * q_glass, axis=-1)  # the identity element
    for i in range(1, len(group)):
        dot = np.sum(quat_mul(group[i], q_data) * q_glass, axis=-1)
        better = dot > best_dot + 1e-12
        best[better] = i
        best_dot[better] = dot[better]
    wrapped = best != 0
    new_coords = np.array(data_coords, dtype=np.double)
    if wrapped.any():
        new_coords[wrapped] = quat_to_stereo(quat_mul(group[best[wrapped]], q_data[wrapped]), R_curv)
    return new_coords, wrapped

def pds_normal_coordinates(coords, curvature_radius):
    """Map stereographic positions to geodesic normal coordinates in Mpc."""
    coords = np.asarray(coords, dtype=np.float64)
    radius = np.linalg.norm(coords, axis=-1)
    scale = np.full_like(radius, 2.0)
    np.divide(2 * curvature_radius * np.arctan(radius / curvature_radius),
              radius, out=scale, where=radius != 0)
    return coords * scale[..., None]


def pds_normal_density(radius, curvature_radius, number_density):
    """Convert physical number density to density per normal-coordinate volume."""
    angle = np.asarray(radius, dtype=np.float64) / curvature_radius
    return number_density * np.sinc(angle / np.pi)**2


def estimate_power_spectrum_fkp(data, randoms, Lbox, P0=1e4, n_radial_bins=32, Nmesh=64, Geometry='spherical', Verbose=False, Lzsim=0.0, Rcurv=None):
    """
    Estimates the power spectrum of a non-periodic zoom-in simulation
    using the FKP estimator with position-dependent weights.

    Parameters
    ----------
    data : ArrayCatalog
        The data catalog containing the simulation snapshot.
    randoms : ArrayCatalog
        The random catalog containing random points for estimating the power spectrum.
    Lbox : float
        The linear size of the periodic box of the 3D Fourier transformation.
    P0 : float, optional
        The characteristic power spectrum amplitude for FKP weights.
    n_radial_bins : int, optional
        The number of radial bins to use for estimating n(r).
    Nmesh : int, optional
        The number of mesh points for the FFT.
    Geometry : str, optional
        The geometry of the simulation: 'spherical', 'cylindrical', or 'pds'.
    Verbose : bool, optional
        If True, print detailed information about the estimation process.
    Lzsim : float, optional
        The length of the simulation box in "z" direction for cylindrical geometry. If 0.0, it defaults to Lbox.
    Rcurv : float, optional
        PDS curvature radius in Mpc, required for PDS normal-coordinate density.
    Returns
    -------
    pk : nbodykit.binned_statistic.BinnedStatistic
        The estimated power spectrum.
    """
    # --- Checking the input parameters ---
    if Geometry not in ['spherical', 'cylindrical', 'pds']:
        raise ValueError("Geometry must be 'spherical', 'cylindrical', or 'pds'.")
    if Geometry == 'pds' and (Rcurv is None or not np.isfinite(Rcurv) or Rcurv <= 0):
        raise ValueError("PDS requires a positive finite curvature radius.")

    # Ensure that the 'Radius' and 'Position' column is present in both data and randoms
    if 'Radius' not in data.columns:
        raise ValueError("Data catalog must contain a 'Radius' column.")
    if 'Radius' not in randoms.columns:
        raise ValueError("Randoms catalog must contain a 'Radius' column.")
    if 'Position' not in data.columns:
        raise ValueError("Data catalog must contain a 'Position' column.")
    if 'Position' not in randoms.columns:
        raise ValueError("Randoms catalog must contain a 'Position' column.")

    # --- Cutting the data and randoms to the specified radius ---

    # Determine the radial bins
    rmin = 0.0
    rmax = np.max([data['Radius'].max(), randoms['Radius'].max()]) 
    radial_bins = np.linspace(rmin, rmax, n_radial_bins + 1)
    bin_centers = 0.5 * (radial_bins[:-1] + radial_bins[1:])

    if Verbose:
        start_time = time.time()
        print(f"\tEstimating power spectrum using FKP estimator...")
        print(f"\tGeometry: {Geometry}")
        print(f"\tBox size: {Lbox:.2f} Mpc")
        print(f"\tData catalog contains {len(data)} particles.")
        print(f"\tRandoms catalog contains {len(randoms)} particles.")
        if Geometry != 'pds':
            print(f"\tUsing {n_radial_bins} radial bins from {rmin:.2f} to {rmax:.2f} Mpc.")

    # Count randoms in each radial shell
    if Geometry == 'pds':
        volume = np.pi**2 * Rcurv**3 / 60.
        nbar = len(data) / volume
        data['NZ'] = pds_normal_density(data['Radius'], Rcurv, nbar)
        randoms['NZ'] = pds_normal_density(randoms['Radius'], Rcurv, nbar)
        if Verbose:
            print(f"\tPDS physical number density: {nbar:.6g} Mpc^-3")
    else:
        counts, _ = np.histogram(randoms['Radius'], bins=radial_bins)
        if Geometry == 'spherical':
            shell_volumes = 4./3. * np.pi * (radial_bins[1:]**3 - radial_bins[:-1]**3)
        else:
            if Lzsim <= 0.0:
                Lzsim = Lbox
            shell_volumes = np.pi * (radial_bins[1:]**2 - radial_bins[:-1]**2) * Lzsim
        n_r = counts / shell_volumes
        data['NZ'] = np.interp(np.array(data['Radius']), bin_centers, np.array(n_r), left=n_r[0], right=n_r[-1])
        randoms['NZ'] = np.interp(np.array(randoms['Radius']), bin_centers, np.array(n_r), left=n_r[0], right=n_r[-1])

    # Calculate the FKP weights
    data['FKPWeight'] = 1.0 / (1.0 + data['NZ'] * P0)
    randoms['FKPWeight'] = 1.0 / (1.0 + randoms['NZ'] * P0)
    
    # The 'Weight' column is used for completeness, which is 1.0 here
    # as the randoms already encode the selection.
    data['Weight'] = 1.0
    randoms['Weight'] = 1.0

    # --- Compute the power spectrum using ConvolvedFFTPower ---

    # Combine data and randoms into an FKPCatalog (https://nbodykit.readthedocs.io/en/binder/api/_autosummary/nbodykit.source.catalog.fkp.html)
    fkp = FKPCatalog(data, randoms,BoxSize=Lbox)

    # Convert to a mesh, specifying the weight columns
    # The box size is automatically determined from the randoms
    mesh = fkp.to_mesh(Nmesh=Nmesh, nbar='NZ', fkp_weight='FKPWeight', comp_weight='Weight')

    # Compute the power spectrum multipoles (here, just the monopole l=0)
    r = ConvolvedFFTPower(mesh, poles=[0], dk=0.01, kmin=0.01)

    if Verbose:
        elapsed_time = time.time() - start_time
        print(f"\tPower spectrum estimation completed in {elapsed_time:.2f} seconds.")

    return r

if __name__ == '__main__':
    start = time.time()
    # --- Welcome message and version information ---
    print(f"StePS Power Spectrum Estimator {_VERSION} by {_AUTHOR}, {_YEAR}")
    print(f"\n\tThis program is free software; you can redistribute it and/or modify\n\tit under the terms of the GNU General Public License as published by\n\tthe Free Software Foundation; either version 2 of the License,\n\tor (at your option) any later version.\n\n\tThis program is distributed in the hope that it will be useful,\n\tbut WITHOUT ANY WARRANTY; without even the implied warranty of\n\tMERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the\n\tGNU General Public License for more details.\n\n")

    # --- Parse command line arguments ---
    parser = argparse.ArgumentParser(description=_DESCRIPTION)
    parser.add_argument('data_path', type=str, help='Path to the HDF5 file containing the simulation snapshot.')
    parser.add_argument('random_path', type=str, help='Path to the HDF5 file containing the random catalog.')
    parser.add_argument('glass_path', type=str, help='Path to the HDF5 file containing the initial glass of the simulation.')
    parser.add_argument('output_path', type=str, help='Path to save the output power spectrum results in ASCII format.')
    parser.add_argument('--P0', type=float, default=1e4, help='Characteristic power spectrum amplitude for FKP weights (default: 1e4).')
    parser.add_argument('--n_radial_bins', type=int, default=2, help='Number of concentric spheres used for estimating the power spectrum (default: 2).')
    parser.add_argument('--radial_bins', type=float, nargs='+', metavar='R', help='Explicit outer-to-inner selection radii in Mpc; overrides --n_radial_bins (not supported for PDS).')
    parser.add_argument('--k_transitions', type=float, nargs='+', metavar='K', help='Increasing transition wavenumbers in 1/Mpc, one between each pair of radial bins.')
    parser.add_argument('--n_FKP_radial_bins', type=int, default=32, help='Number of radial bins for estimating n(r) within a single FKP estimator (default: 32).')
    parser.add_argument('--Nmesh', type=int, default=256, help='Number of mesh points for the FFT (default: 256).')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose output.')
    parser.add_argument('--ShotNoise', action='store_true', help='Calculate and subtract shot noise from the power spectrum.')
    parser.add_argument('--PDSWrapped', type=str, default='unwrap', choices=['keep', 'drop', 'unwrap'], help="PDS only: handling of the particles that crossed the faces of the fundamental domain relative to the glass. 'unwrap' maps them to their image closest to the glass particle, 'drop' removes them from the data and the glass, 'keep' leaves them as they are (default: unwrap).")
    parser.add_argument('--Geometry', type=str, default='spherical', choices=['spherical', 'cylindrical', 'pds'], help="Geometry of the simulation (default: spherical). 'pds' is for Poincare Dodecahedral Space simulations: the full volume is used, so --n_radial_bins is ignored.")
    args = parser.parse_args()
    if args.n_radial_bins < 1 and args.radial_bins is None:
        parser.error("--n_radial_bins must be positive.")
    if args.n_FKP_radial_bins < 1:
        parser.error("--n_FKP_radial_bins must be positive.")
    if args.Geometry == 'pds' and (args.radial_bins is not None or args.k_transitions is not None):
        parser.error("PDS uses a single full-volume selection and does not support radial bins or transitions.")

    # --- Check if the input files exist ---
    if not exists(args.data_path):
        print(f"Error: Data file '{args.data_path}' does not exist.")
        sys.exit(1)
    if not exists(args.random_path):
        print(f"Error: Randoms file '{args.random_path}' does not exist.")
        sys.exit(1)
    if not exists(args.glass_path):
        print(f"Error: Glass file '{args.glass_path}' does not exist.")
        sys.exit(1)
    
    # --- Load the data and randoms from HDF5 files ---
    data_hdf5 = HDFCatalog(args.data_path, dataset='PartType1')
    randoms_hdf5 = HDFCatalog(args.random_path, dataset='PartType1')
    glass_hdf5 = HDFCatalog(args.glass_path, dataset='PartType1')
    if len(data_hdf5) != len(glass_hdf5):
        parser.error("The snapshot and glass must contain the same particles in the same order.")
    if not np.array_equal(np.asarray(data_hdf5['ParticleIDs']), np.asarray(glass_hdf5['ParticleIDs'])):
        parser.error("The snapshot and glass ParticleIDs must match in the same order.")

    # --- Load the cosmology parameters from the data catalog ---
    Parameters = Load_params_from_HDF5_snap(args.data_path, LEGACY_MODE=False)
    # Calculate the (z=0) critical and matter density
    rho_crit = 3*(Parameters['h']*100)**2/(8*np.pi)/UNIT_V/UNIT_V #in internal units [10^11 M_sun/Mpc^3]
    rho_mean = Parameters['Om']*rho_crit

    # --- Preparing the data and randoms ---
    if args.verbose:
        print(f"-------------------------------------\nLoaded data from {args.data_path} with {len(data_hdf5)} particles.")
        print(f"Loaded randoms from {args.random_path} with {len(randoms_hdf5)} particles.")
        print(f"Loaded glass from {args.glass_path} with {len(glass_hdf5)} particles.\n--------------------------------------\n")
    # Calculate the radial distance for each data and random particle
    if args.Geometry in ('spherical', 'pds'):
        randoms_hdf5['Radius'] = np.sqrt(randoms_hdf5['Coordinates'][:, 0]**2 + randoms_hdf5['Coordinates'][:, 1]**2 + randoms_hdf5['Coordinates'][:, 2]**2)
        data_hdf5['Radius'] = np.sqrt(data_hdf5['Coordinates'][:, 0]**2 + data_hdf5['Coordinates'][:, 1]**2 + data_hdf5['Coordinates'][:, 2]**2)
        glass_hdf5['Radius'] = np.sqrt(glass_hdf5['Coordinates'][:, 0]**2 + glass_hdf5['Coordinates'][:, 1]**2 + glass_hdf5['Coordinates'][:, 2]**2)
    elif args.Geometry == 'cylindrical':
        randoms_hdf5['Radius'] = np.sqrt(randoms_hdf5['Coordinates'][:, 0]**2 + randoms_hdf5['Coordinates'][:, 1]**2)
        data_hdf5['Radius'] = np.sqrt(data_hdf5['Coordinates'][:, 0]**2 + data_hdf5['Coordinates'][:, 1]**2)
        glass_hdf5['Radius'] = np.sqrt(glass_hdf5['Coordinates'][:, 0]**2 + glass_hdf5['Coordinates'][:, 1]**2)
    Rmax = np.double(data_hdf5['Radius'].max())  # Maximum radius in the data
    # getting the minimal and maximal particle masses, and the spatial resolution
    min_mass = np.double(data_hdf5['Masses'].min())
    Npart_min = data_hdf5['Masses'][data_hdf5['Masses'] <= 1.1*min_mass].size  # Number of particles with close to minimal mass
    max_mass = np.double(data_hdf5['Masses'].max())
    tot_mass = np.double(data_hdf5['Masses'].sum())  # Total mass of the particles in the data catalog
    if args.Geometry == 'spherical':
        Rsim = np.cbrt(3 * tot_mass / (4 * np.pi * rho_mean)) # The radius of the simulation sphere in Mpc, calculated from the total mass and the mean density
        k_min = np.pi/Rsim # The minimal resolved wavenumber in the simulation volume, in 1/Mpc
    elif args.Geometry == 'pds':
        if not np.isclose(min_mass, max_mass, rtol=1e-5, atol=0.0):
            parser.error("PDS FKP currently assumes a uniform-resolution, equal-mass snapshot.")
        with h5py.File(args.data_path, 'r') as f:
            if 'R_curvature_Mpc' not in f['Header'].attrs:
                print("Error: 'R_curvature_Mpc' is missing from the header of the data file, it is not a PDS snapshot.")
                sys.exit(1)
            R_curv = np.double(f['Header'].attrs['R_curvature_Mpc'])
        if not np.isfinite(R_curv) or R_curv <= 0:
            parser.error("The PDS curvature radius must be positive and finite.")
        V_pds = 2*np.pi**2*R_curv**3/120. # Volume of the Poincare dodecahedral space (S^3/I*)
        Rsim = np.cbrt(3 * V_pds / (4 * np.pi)) # Radius of the sphere with the same volume as the PDS
        k_min = np.pi/Rmax
    elif args.Geometry == 'cylindrical':
        with h5py.File(args.glass_path, 'r') as f:
            Lsim = float(f['Header'].attrs['BoxSize'])
        if not np.isfinite(Lsim) or Lsim <= 0:
            parser.error("The glass header BoxSize must be a positive cylindrical period.")
        z_origin = float(glass_hdf5['Coordinates'][:, 2].min())
        Rsim = np.sqrt(tot_mass / (np.pi * rho_mean * Lsim)) # The radius of the simulation cylinder in Mpc, calculated from the total mass and the mean density)
        k_min = 2*np.pi/np.max((2*Rsim,Lsim)) # The minimal resolved wavenumber in the simulation volume, in 1/Mpc
    dmean_Rsim = np.cbrt(max_mass/rho_mean) # The spatial resolution at Rsim, in Mpc
    dmean_Rcentral = np.cbrt(min_mass/rho_mean) # The spatial resolution at Rcentral, in Mpc
    k_max_Rsim = 2*np.pi/dmean_Rsim # The maximal resolved wavenumber my the maximal mass particles in 1/Mpc
    
    # the maximum radius of the minimal mass particle defines the radius of the central, constant resolution region
    glass_min_mass = np.double(glass_hdf5['Masses'].min())
    Rcentral = np.double(glass_hdf5['Radius'][glass_hdf5['Masses'] <= 1.1*glass_min_mass].max())
    if args.Geometry == 'pds':
        Rmax = np.max((Rmax, np.double(randoms_hdf5['Radius'].max()), np.double(glass_hdf5['Radius'].max())))  # The PDS is not a zoom-in run: the full volume is used
        Rcentral = Rmax
        if args.PDSWrapped != 'keep':
            data_coords_new, wrapped = match_pds_images(np.array(data_hdf5['Coordinates']), np.array(glass_hdf5['Coordinates']), R_curv)
            print(f"Number of particles wrapped around the PDS fundamental domain: {wrapped.sum()} ({args.PDSWrapped})")
            if args.PDSWrapped == 'unwrap':
                data_hdf5['Coordinates'] = data_coords_new
                data_hdf5['Radius'] = np.sqrt(np.sum(data_coords_new**2, axis=1))
            else:
                data_hdf5 = data_hdf5[~wrapped]
                glass_hdf5 = glass_hdf5[~wrapped]
        # Unwrap in the stereographic chart before projecting all catalogs.
        for catalog in (data_hdf5, randoms_hdf5, glass_hdf5):
            coords = pds_normal_coordinates(catalog['Coordinates'], R_curv)
            catalog['Coordinates'] = coords
            catalog['Radius'] = np.linalg.norm(coords, axis=1)
        Rmax = np.max((np.double(data_hdf5['Radius'].max()), np.double(randoms_hdf5['Radius'].max()), np.double(glass_hdf5['Radius'].max())))
        Rcentral = Rmax
        k_min = np.pi / Rmax


    # --- Print some information about the data ---
    print("\nCosmological Parameters:\n------------------------")
    print(f"Redshift = \t\t{Parameters['Redshift']}\nOmega_m =\t\t{Parameters['Om']:.4f}\nOmega_lambda =\t\t{Parameters['Ol']:.4f}\nOmega_radiation =\t{Parameters['Or']:.4f}\nH0 =\t\t\t{100.0*Parameters['h']:.2f} km/s/Mpc")
    if Parameters["Model"] == "wCDM" or Parameters["Model"] == "w0waCDM":
        print(f"w0 = {Parameters['w0']:.2f}")
    if Parameters["Model"] == "w0waCDM":
        print(f"wa = {Parameters['wa']:.2f}")
    if args.verbose:
        print(f"Critical density =\t{1e11*rho_crit:.4e} M_sun/Mpc^3\nMean density =\t\t{1e11*rho_mean:.4e} M_sun/Mpc^3\n")
        
    print(f"\nSimulation geometry:\n--------------------\nRsim =\t\t\t{Rsim:.2f} Mpc\nRmax =\t\t\t{Rmax:.2f} Mpc\nRcentral =\t\t{Rcentral:.2f} Mpc")
    if args.Geometry == 'pds':
        print(f"Rcurv =\t\t\t{R_curv:.2f} Mpc")
    if args.Geometry == 'cylindrical':
        print(f"Lsim =\t\t\t{Lsim:.2f} Mpc")
    print(f"Min particle mass =\t{1e11*min_mass:.4e} M_sun\nMax particle mass =\t{1e11*max_mass:.4e} M_sun\n")
    print(f"Mean particle separation at Rsim = \t{dmean_Rsim:.2f} Mpc \t(k_min={k_min:.5f} Mpc^-1; k_max = {k_max_Rsim:.4f} Mpc^-1; k_max/k_min={k_max_Rsim/k_min:.1f})\nMean particle separation at Rcentral = \t{dmean_Rcentral:.2f} Mpc \t(k_min = {2*np.pi/Rcentral:.4f} Mpc^-1; k_max = {2*np.pi/dmean_Rcentral:.4f} Mpc^-1)\n")
    print(f"Number of particles in the data catalog: {len(data_hdf5)}")
    print(f"Number of minimal mass particles in the data catalog: {Npart_min}")

    # --- Estimate the power spectrum ---
    # we use different "rmax" radius for the FKP estimator to estimate the power spectrum at different scales
    if args.Geometry == 'pds':
        rmax_array = np.array([Rmax])  # single estimate using the full volume
    elif args.radial_bins is not None:
        rmax_array = np.asarray(args.radial_bins)
    else:
        rmax_array = np.linspace(Rsim, Rcentral, args.n_radial_bins)
    if args.Geometry != 'pds':
        validate_bin_options(parser, args, rmax_array)
    print("Using the following radial bins to calculate the Power-spectrum: ",rmax_array, "Mpc")
    k_final = np.array([],dtype=np.double)  # Initialize an empty array for k values
    P_final = np.array([],dtype=np.double) # Initialize an empty array for P(k) values
    transitions = []
    for i in range(len(rmax_array)):
        # Set the maximum radius for the analysis
        rmax = rmax_array[i]
        # Determine the bulk motion from the particles initially in this glass selection.
        glass_mask = glass_hdf5['Radius'] <= rmax
        randoms_mask = randoms_hdf5['Radius'] <= rmax
        if args.Geometry == 'pds':
            data_position = data_hdf5['Coordinates']
            data_radius = data_hdf5['Radius']
        else:
            period = Lsim if args.Geometry == 'cylindrical' else None
            bulk_shift = particle_displacements(data_hdf5['Coordinates'][glass_mask],
                                                glass_hdf5['Coordinates'][glass_mask], period).mean(axis=0)
            data_position = recenter_positions(data_hdf5['Coordinates'], bulk_shift, period,
                                               z_origin if period is not None else 0.0)
            ndim = 2 if args.Geometry == 'cylindrical' else 3
            data_radius = np.sqrt((data_position[:, :ndim]**2).sum(axis=1))
            if args.verbose:
                print(f"Bin {i}: bulk displacement = {bulk_shift} Mpc")
        data_radius = np.asarray(data_radius)
        data_mask = data_radius <= rmax
        data = ArrayCatalog({'Radius': data_radius[data_mask],
                            'Position': np.asarray(data_position)[data_mask],
                            'Masses': np.asarray(data_hdf5['Masses'])[data_mask]})
        randoms = ArrayCatalog({'Radius': randoms_hdf5['Radius'][randoms_mask],
                                'Position': randoms_hdf5['Coordinates'][randoms_mask]})
        glass = ArrayCatalog({'Radius': glass_hdf5['Radius'][glass_mask],
                              'Position': glass_hdf5['Coordinates'][glass_mask],
                              'Masses': glass_hdf5['Masses'][glass_mask]})
        mass_res_bin = (np.double(data_hdf5['Masses'][glass_mask].max())
                        if args.Geometry != 'pds' else np.double(data['Masses'].max()))
        d_mean_bin = np.cbrt(3 * mass_res_bin / (4 * np.pi * rho_mean))  # The spatial resolution at the current rmax, in Mpc
        # Calculate the mean displacement between data and glass coordinates, but only for the particles with maximal mass
        displacement_mask = np.logical_and(data_hdf5['Masses'] <= mass_res_bin, data_hdf5['Masses'] > 0.95*mass_res_bin)  # Use a mask to only consider particles with mass smaller than the current bin's mass resolution
        mean_displacement = get_mean_displacement(data_hdf5['Coordinates'][displacement_mask], glass_hdf5['Coordinates'][displacement_mask], d_mean_bin, Lsim if args.Geometry == 'cylindrical' else None)
        if i == 0:
            k_min_bin = np.pi/rmax   # The minimum wavenumber for the current bin, in 1/Mpc
            k_max_bin = 0.75*np.pi/d_mean_bin  # The maximum wavenumber for the current bin, in 1/Mpc, limited to 75% of the Nyquist frequency to be conservative
        else:
            k_min_bin = k_max_bin_prev # The minimum wavenumber for the current bin is the maximum wavenumber of the previous bin, in 1/Mpc
            k_max_bin = 2.0*np.pi/d_mean_bin  # The maximum wavenumber for the current bin, in 1/Mpc
        if args.k_transitions is not None and i < len(rmax_array) - 1:
            k_max_bin = args.k_transitions[i]
        if k_max_bin <= k_min_bin:
            parser.error(f"Bin {i} has no wavenumber range: lower bound {k_min_bin:.6g}, upper bound {k_max_bin:.6g}.")
        if args.verbose:
            print(f"\nBin {i}: Estimating power spectrum with FKP estimator using rmax = {rmax:.2f} Mpc. Mass resolution = {1e11*mass_res_bin:.4e} Msol, k_min = {k_min_bin:.4f} Mpc^-1, k_max = {k_max_bin:.4f} Mpc^-1, dmean = {d_mean_bin:.2f} Mpc")
            print(f"Mean displacement for rmax = {rmax:.2f} Mpc: {mean_displacement:.4f} times the mean particle separation ({d_mean_bin:.2f} Mpc)")
        # The number of FKP radial bins is defined for the smallest rmax, so we need to scale it for larger rmax values
        FKP_radial_bins = max(1, int(args.n_FKP_radial_bins * (rmax/Rcentral)))
        if args.Geometry == 'spherical':
            pk_result_rand = estimate_power_spectrum_fkp(data, randoms, 4.0*rmax, P0=args.P0, n_radial_bins=FKP_radial_bins, Nmesh=args.Nmesh, Verbose=args.verbose)
            pk_result_glass = estimate_power_spectrum_fkp(data, glass, 4.0*rmax, P0=args.P0, n_radial_bins=FKP_radial_bins, Nmesh=args.Nmesh, Verbose=args.verbose)
        elif args.Geometry == 'pds':
            pk_result_rand = estimate_power_spectrum_fkp(data, randoms, 4.0*rmax, P0=args.P0, n_radial_bins=FKP_radial_bins, Nmesh=args.Nmesh, Verbose=args.verbose, Geometry='pds', Rcurv=R_curv)
            pk_result_glass = estimate_power_spectrum_fkp(data, glass, 4.0*rmax, P0=args.P0, n_radial_bins=FKP_radial_bins, Nmesh=args.Nmesh, Verbose=args.verbose, Geometry='pds', Rcurv=R_curv)
        elif args.Geometry == 'cylindrical':
            Lestimatorbox = np.max((2*rmax, Lsim))  # The box size for the cylindrical estimator is the maximum of 2*Rsim and Lsim
            pk_result_rand = estimate_power_spectrum_fkp(data, randoms, Lestimatorbox, P0=args.P0, n_radial_bins=FKP_radial_bins, Nmesh=args.Nmesh, Verbose=args.verbose, Geometry=args.Geometry, Lzsim=Lsim)
            pk_result_glass = estimate_power_spectrum_fkp(data, glass, Lestimatorbox, P0=args.P0, n_radial_bins=FKP_radial_bins, Nmesh=args.Nmesh, Verbose=args.verbose, Geometry=args.Geometry, Lzsim=Lsim)
        Poisson_ratio = erf(0.25*mean_displacement) # if this is close to 1, the particles can be considered as Poisson distributed, if close to 0, they are close to glass
        #Poisson_ratio = 1.0
        if args.verbose:
                print(f"The Poisson ratio in this bin: {Poisson_ratio:.4f}")
        if args.ShotNoise:
            # The power spectrum monopole is in the 'power' column, after subtracting shot noise
            Pk = Poisson_ratio*(pk_result_rand.poles['power_0'].real - pk_result_rand.attrs['shotnoise']/2) + (1-Poisson_ratio)*pk_result_glass.poles['power_0'].real
        else:
            # The power spectrum monopole is in the 'power' column, without subtracting shot noise
            Pk = Poisson_ratio*pk_result_rand.poles['power_0'].real + (1-Poisson_ratio)*pk_result_glass.poles['power_0'].real
        available_kmax = pk_result_rand.poles['k'][~np.isnan(pk_result_rand.poles['k'])].max()
        if args.k_transitions is not None and i < len(rmax_array) - 1 and k_max_bin > available_kmax:
            parser.error(f"Transition {k_max_bin:.6g} exceeds bin {i}'s FFT range ({available_kmax:.6g} 1/Mpc).")
        k_max_bin = np.min([available_kmax, k_max_bin])
        if k_max_bin <= k_min_bin:
            parser.error(f"Bin {i} has no wavenumber range within the FFT mesh.")
        if i < len(rmax_array) - 1:
            transitions.append(k_max_bin)
        k_max_bin_prev = k_max_bin  # Update the previous kmax for the next iteration
        # Store the k values and P(k) for this bin to the final lists within k_min_bin and k_max_bin
        k_mask = np.logical_and(pk_result_rand.poles['k']>=k_min_bin, pk_result_rand.poles['k']<k_max_bin)
        k_final = np.append(k_final,np.array(pk_result_rand.poles['k'][k_mask]))
        P_final = np.append(P_final,np.array(Pk[k_mask]))
        if args.verbose:
            print(pk_result_rand.poles)
    transition_text = ' '.join(map(str, transitions)) if transitions else 'none'
    print(f"Transition wavenumbers [1/Mpc]: {transition_text}")
    # --- Save the results ---
    
    # --- Save the results to an ASCII file ---
    with open(args.output_path, 'w') as f:
        f.write("# Real-space DM power spectrum, calculated with StePS_Pk.py " + _VERSION + "\n")
        f.write(f"# Cosmological parameters: z={Parameters['Redshift']}, Omega_m={Parameters['Om']:.4f}, Omega_lambda={Parameters['Ol']:.4f}, h={Parameters['h']:.4f}")
        if Parameters["Model"] == "wCDM" or Parameters["Model"] == "w0waCDM":
            f.write(f"# w0={Parameters['w0']:.2f}")
        if Parameters["Model"] == "w0waCDM":
            f.write(f"# wa={Parameters['wa']:.2f}")
        f.write("\n")
        f.write(f"# Simulation parameters: ")
        if args.Geometry == 'cylindrical':
            f.write(f"Geometry: Cylindrical, Rsim={Rsim:.2f} Mpc, Rcentral={Rcentral:.2f} Mpc,  Lsim={Lsim:.2f} Mpc, ")
        elif args.Geometry == 'pds':
            f.write(f"Geometry: PDS, Rcurv={R_curv:.2f} Mpc, Rmax={Rmax:.2f} Mpc, ")
        else:
            f.write(f"Geometry: Spherical, Rsim={Rsim:.2f} Mpc, Rcentral={Rcentral:.2f} Mpc, ")
        f.write(f"Min particle mass={1e11*min_mass:.4e} M_sun, Max particle mass={1e11*max_mass:.4e} M_sun\n")
        if args.Geometry == 'pds':
            f.write("# PDS: Euclidean FKP in geodesic normal coordinates; NZ uses N/V_PDS times the normal-coordinate volume Jacobian.\n")
        f.write(f"# Power spectrum estimator parameters: P0={args.P0}, Number of radial bins={len(rmax_array)}, Number of n(r) bins={args.n_FKP_radial_bins}, Nmesh={args.Nmesh}, ShotNoise subtracted={args.ShotNoise}\n")
        f.write(f"# Selection radii [Mpc]: {' '.join(map(str, rmax_array))}\n")
        if transitions:
            f.write(f"# Transition wavenumbers [1/Mpc]: {transition_text}\n")
        f.write("# k [1/Mpc]  P(k) [Mpc^3]\n")
        for k, p in zip(k_final, P_final):
            f.write(f"{k:.7f} {p:.7e}\n")
    end = time.time()
    print(f"\nPower spectrum results saved to '{args.output_path}'.")
    print(f"Total execution time: {end - start:.2f} seconds.\n")