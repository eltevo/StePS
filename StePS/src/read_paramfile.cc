/********************************************************************************/
/*  StePS - STEreographically Projected cosmological Simulations                */
/*    Copyright (C) 2017-2026 Gabor Racz                                        */
/*                                                                              */
/*    This program is free software; you can redistribute it and/or modify      */
/*    it under the terms of the GNU General Public License as published by      */
/*    the Free Software Foundation; either version 2 of the License, or         */
/*    (at your option) any later version.                                       */
/*                                                                              */
/*    This program is distributed in the hope that it will be useful,           */
/*    but WITHOUT ANY WARRANTY; without even the implied warranty of            */
/*    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             */
/*    GNU General Public License for more details.                              */
/********************************************************************************/

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "mpi.h"
#include "global_variables.h"

#define BUFF_SIZE 1024

#ifdef USE_SINGLE_PRECISION
typedef float REAL;
#define REAL_SCAN_FORMAT "%*s\t%f"
#else
typedef double REAL;
#define REAL_SCAN_FORMAT "%*s\t%lf"
#endif

char in_file[BUFF_SIZE];

void BCAST_global_parameters();

void read_param(FILE *param_file);

void BCAST_global_parameters()
{
	//Cosmological parameters
	MPI_Bcast(&Omega_b,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
	MPI_Bcast(&Omega_lambda,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
	MPI_Bcast(&Omega_m,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
	MPI_Bcast(&Omega_r,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
	MPI_Bcast(&H0,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
#if COSMOPARAM==1
	MPI_Bcast(&w0,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
#elif COSMOPARAM==2
	MPI_Bcast(&w0,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
	MPI_Bcast(&wa,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
#endif
	MPI_Bcast(&COSMOLOGY,1,MPI_INT,0,MPI_COMM_WORLD);
	MPI_Bcast(&RESTART,1,MPI_INT,0,MPI_COMM_WORLD);
	//Simulation parameters
	//the rank != 0 tasks do not need all of the simulation parameters
	MPI_Bcast(&IS_PERIODIC,1,MPI_INT,0,MPI_COMM_WORLD);
	MPI_Bcast(&a_max,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
	MPI_Bcast(&a_start,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
	MPI_Bcast(&COMOVING_INTEGRATION,1,MPI_INT,0,MPI_COMM_WORLD);
	MPI_Bcast(&OUTPUT_TIME_VARIABLE,1,MPI_INT,0,MPI_COMM_WORLD);
	MPI_Bcast(&TIME_LIMIT_IN_MINS,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
#ifdef USE_SINGLE_PRECISION
	MPI_Bcast(&L,1,MPI_FLOAT,0,MPI_COMM_WORLD);
	MPI_Bcast(&Rsim,1,MPI_FLOAT,0,MPI_COMM_WORLD);
	MPI_Bcast(&ACC_PARAM,1,MPI_FLOAT,0,MPI_COMM_WORLD);
	MPI_Bcast(&ParticleRadi,1,MPI_FLOAT,0,MPI_COMM_WORLD);
#else
	MPI_Bcast(&L,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
	MPI_Bcast(&Rsim,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
	MPI_Bcast(&ACC_PARAM,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
	MPI_Bcast(&ParticleRadi,1,MPI_DOUBLE,0,MPI_COMM_WORLD);
#endif
#if defined(POINCARE_DODECAHEDRAL)
#ifdef USE_SINGLE_PRECISION
	MPI_Bcast(&PDS_R_CURV, 1, MPI_FLOAT, 0, MPI_COMM_WORLD);
#else
	MPI_Bcast(&PDS_R_CURV, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif
#endif
#if defined(PERIODIC_Z)
	MPI_Bcast(&RADIAL_FORCE_ACCURACY,1,MPI_INT,0,MPI_COMM_WORLD);
	MPI_Bcast(&RADIAL_FORCE_TABLE_SIZE,1,MPI_INT,0,MPI_COMM_WORLD);
#endif
#ifdef USE_BH
	MPI_Bcast(&RADIAL_BH_FORCE_CORRECTION,1,MPI_INT,0,MPI_COMM_WORLD);
	MPI_Bcast(&RADIAL_BH_FORCE_TABLE_SIZE,1,MPI_INT,0,MPI_COMM_WORLD);
	MPI_Bcast(&RADIAL_BH_FORCE_TABLE_ITERATION,1,MPI_INT,0,MPI_COMM_WORLD);
#endif
return;
}

void BCAST_MPI_particle_ranges()
{
	//Bcasting the particle ranges
	int array_value_buffer[3];
	if(rank == 0)
	{
		//sending the data
		for(int i=1;i<numtasks;i++)
		{
			for(int array_index=0; array_index<3; array_index++)
				array_value_buffer[array_index] = mpi_particle_range[i][array_index];
			MPI_Send(array_value_buffer, 3, MPI_INT, i, i, MPI_COMM_WORLD);
		}
	}
	else
	{
		//receiving the data
		MPI_Recv(array_value_buffer, 3, MPI_INT, 0, rank, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
		ID_MPI_min = array_value_buffer[0];
		ID_MPI_max = array_value_buffer[1];
		N_mpi_thread = array_value_buffer[2];
	}
	return;
}

void read_param(FILE *param_file)
{
int i;
char c[BUFF_SIZE];
RESTART = 0;
bool restart_output_format_valid = true;
#if defined(POINCARE_DODECAHEDRAL)
PDS_R_CURV = 0.0;
#endif
#if defined(PERIODIC_Z)
RADIAL_FORCE_ACCURACY = 1000; //number of points used in the integration for the lookup table. (Setting up some default value in the case for older parameter files)
RADIAL_FORCE_TABLE_SIZE = 1000; //size of the lookup table for the radial force calculation. (Setting up some default value in the case for older parameter files)
#endif
#ifdef USE_BH
RADIAL_BH_FORCE_CORRECTION = 0; //default value for the radial BH force correction
//default value for the glass file used in the radial BH force correction is "None":
strncpy(GLASS_FILE_FOR_BH_FORCE_CORRECTION, "None", sizeof(GLASS_FILE_FOR_BH_FORCE_CORRECTION) - 1);
GLASS_FILE_FOR_BH_FORCE_CORRECTION[sizeof(GLASS_FILE_FOR_BH_FORCE_CORRECTION) - 1] = '\0'; // Ensure null-termination
RADIAL_BH_FORCE_TABLE_SIZE = 64; //default value for the radial BH force table size
RADIAL_BH_FORCE_TABLE_ITERATION = 4; //default value for the radial BH force table iteration
#endif

printf("Reading parameter file...\n");
while(!feof(param_file))
{
	fgets(c, BUFF_SIZE, param_file);
	char key[BUFF_SIZE], value[BUFF_SIZE], extra[BUFF_SIZE];
	int fields = sscanf(c, "%1023s %1023s %1023s", key, value, extra);
	if(fields >= 1 && strcmp(key, "RESTART") == 0)
	{
		char *end = value;
		long restart_value = fields >= 2 ? strtol(value, &end, 10) : -1;
		if(fields < 2 || (fields == 3 && extra[0] != '#') ||
		   end == value || *end != '\0' || (restart_value != 0 && restart_value != 1))
			RESTART = -1;
		else
			RESTART = (int)restart_value;
	}
	if(strstr(c, "Omega_b") != NULL)
	{
		sscanf(c, "%*s\t%lf", &Omega_b);
	}
	if(strstr(c, "Omega_lambda") != NULL)
	{
		sscanf(c, "%*s\t%lf", &Omega_lambda);
	}
	if(strstr(c, "Omega_m") != NULL)
	{
		sscanf(c, "%*s\t%lf", &Omega_m);
	}
	if(strstr(c, "Omega_r") != NULL)
	{
		sscanf(c, "%*s\t%lf", &Omega_r);
	}
	if(strstr(c, "HubbleConstant") != NULL)
	{
		sscanf(c, "%*s\t%lf", &H0);
		//We convert the km/s/Mpc to our unit system:
		H0 = H0/UNIT_V;
	}
	if(strstr(c, "IC_FILE") != NULL)
	{
		sscanf(c, "%*s\t%s", IC_FILE);
	}
	if(strstr(c, "L_BOX") != NULL)
	{
		sscanf(c, REAL_SCAN_FORMAT, &L);
	}
	if(strstr(c, "IS_PERIODIC") != NULL)
	{
		sscanf(c, "%*s\t%i", &IS_PERIODIC);
		#if !defined(PERIODIC_Z)
		if(IS_PERIODIC > 4)
		{
			printf("Error: IS_PERIODIC > 4: No such boundary condition: IS_PERIODIC is set to 4");
			IS_PERIODIC = 4;
		}
		#endif
	}

	if(strstr(c, "OUTPUT_FORMAT") != NULL)
	{
		sscanf(c, "%*s\t%i", &OUTPUT_FORMAT);
#ifdef HAVE_HDF5
		restart_output_format_valid = OUTPUT_FORMAT == 0 || OUTPUT_FORMAT == 2;
		if(OUTPUT_FORMAT != 0 && OUTPUT_FORMAT != 2)
		{
			printf("Error: Unkown output format %i. The supported formats are: 0 (ASCII) and 2 (HDF5).\nOUTPUT_FORMAT is set to 0 (ASCII).\n", OUTPUT_FORMAT);
			OUTPUT_FORMAT = 0;
		}
#else
		restart_output_format_valid = OUTPUT_FORMAT == 0;
		if(OUTPUT_FORMAT != 0)
		{
			printf("Error: Unkown output format %i. The only supported format is 0 (ASCII).\nOUTPUT_FORMAT is set to 0 (ASCII).\n", OUTPUT_FORMAT);
			OUTPUT_FORMAT = 0;
	}
#endif
  }
	if(strstr(c, "OUT_DIR") != NULL)
	{
		sscanf(c, "%*s\t%s", OUT_DIR);
		for(i=9; c[i] != '\n';i++)
		{
		}
		if(OUT_DIR[i-10]!='/')
			OUT_DIR[i-9]='/';
	}
	if(strstr(c, "a_max") != NULL)
	{
		sscanf(c, "%*s\t%lf", &a_max);
	}
	if(strstr(c, "SNAPSHOT_START_NUMBER") != NULL)
	{
		sscanf(c, "%*s\t%u", &N_snapshot);
	}
	if(strstr(c, "ACC_PARAM") != NULL)
	{
		sscanf(c, REAL_SCAN_FORMAT, &ACC_PARAM);
	}
	if(strstr(c, "STEP_MIN") != NULL)
	{
		sscanf(c, "%*s\t%lf", &h_min);
	}
	if(strstr(c, "COSMOLOGY") != NULL)
	{
		sscanf(c, "%*s\t%i", &COSMOLOGY);
	}
	if(strstr(c, "a_start") != NULL)
	{
		sscanf(c, "%*s\t%lf", &a_start);
		if(COSMOLOGY == 1)
			a_prev = a_start;
		else
			a_prev = 1;
	}
	if(strstr(c, "STEP_MAX") != NULL)
	{
		sscanf(c, "%*s\t%lf", &h_max);
	}
	if(strstr(c, "COMOVING_INTEGRATION") != NULL)
	{
		sscanf(c, "%*s\t%i", &COMOVING_INTEGRATION);
		if(COMOVING_INTEGRATION>1)
			COMOVING_INTEGRATION = 1;

		if(COMOVING_INTEGRATION<0)
			COMOVING_INTEGRATION = 0;
	}
	if(strstr(c, "TIME_LIMIT_IN_MIN") != NULL)
	{
		sscanf(c, "%*s\t%lf", &TIME_LIMIT_IN_MINS);
	}
	if(strstr(c, "FIRST_T_OUT") != NULL)
	{
		sscanf(c, "%*s\t%lf", &FIRST_T_OUT);
	}
	if(strstr(c, "IC_FORMAT") != NULL)
	{
		sscanf(c, "%*s\t%i", &IC_FORMAT);
	}
	if(strstr(c, "OUTPUT_TIME_VARIABLE") != NULL)
	{
		sscanf(c, "%*s\t%i", &OUTPUT_TIME_VARIABLE);
	}
	if(strstr(c, "OUT_LST") != NULL)
	{
		sscanf(c, "%*s\t%s", OUT_LST);
	}
	if(strstr(c, "H_OUT") != NULL)
	{
		sscanf(c, "%*s\t%lf", &H_OUT);
	}

	if(strstr(c, "PARTICLE_RADII") != NULL)
	{
		sscanf(c, REAL_SCAN_FORMAT, &ParticleRadi);
	}
	if(strstr(c, "MIN_REDSHIFT") != NULL)
	{
		sscanf(c, "%*s\t%lf", &MIN_REDSHIFT);
	}
	if(strstr(c, "REDSHIFT_CONE") != NULL)
	{
		sscanf(c, "%*s\t%i", &REDSHIFT_CONE);
	}
	if(strstr(c, "H_INDEPENDENT_UNITS") != NULL)
	{
		sscanf(c, "%*s\t%i", &H0_INDEPENDENT_UNITS);
	}
	#if COSMOPARAM==1 || COSMOPARAM==2
	if(strstr(c, "w0") != NULL)
	{
		sscanf(c, "%*s\t%lf", &w0);
	}
	#endif
	#if COSMOPARAM==2
	if(strstr(c, "wa") != NULL)
	{
		sscanf(c, "%*s\t%lf", &wa);
	}
	#elif COSMOPARAM==-1
	if(strstr(c, "EXPANSION_FILE") != NULL)
	{
		sscanf(c, "%*s\t%s", EXPANSION_FILE);
	}
	if(strstr(c, "INTERPOLATION_ORDER") != NULL)
	{
		sscanf(c, "%*s\t%i", &INTERPOLATION_ORDER);
	}
	#endif
	if(strstr(c, "R_SIM") != NULL)
	{
		sscanf(c, REAL_SCAN_FORMAT, &Rsim);
	}
	#if defined(POINCARE_DODECAHEDRAL)
	if(strstr(c, "PDS_R_CURV") != NULL)
	{
		sscanf(c, REAL_SCAN_FORMAT, &PDS_R_CURV);
	}
	#endif
	#if defined(PERIODIC_Z)
	if(strstr(c, "RADIAL_FORCE_ACCURACY") != NULL)
	{
		sscanf(c, "%*s\t%i", &RADIAL_FORCE_ACCURACY);
		if(RADIAL_FORCE_ACCURACY < 10)
		{
			printf("Error: RADIAL_FORCE_ACCURACY < 10. It is set to 10.\n");
			RADIAL_FORCE_ACCURACY = 10;
		}
	}
	if(strstr(c, "RADIAL_FORCE_TABLE_SIZE") != NULL)
	{
		sscanf(c, "%*s\t%i", &RADIAL_FORCE_TABLE_SIZE);
		if(RADIAL_FORCE_TABLE_SIZE < 5)
		{
			printf("Error: RADIAL_FORCE_TABLE_SIZE < 5. It is set to 5.\n");
			RADIAL_FORCE_TABLE_SIZE = 5;
		}
	}
	#endif
	#ifdef USE_BH
	if(strstr(c, "RADIAL_BH_FORCE_CORRECTION") != NULL)
	{
		sscanf(c, "%*s\t%i", &RADIAL_BH_FORCE_CORRECTION);
		if(RADIAL_BH_FORCE_CORRECTION != 0 && RADIAL_BH_FORCE_CORRECTION != 1)
		{
			printf("Error: RADIAL_BH_FORCE_CORRECTION must be 0 or 1. It is set to 0.\n");
			RADIAL_BH_FORCE_CORRECTION = 0;
		}
	}
	if(strstr(c, "GLASS_FILE_FOR_BH_FORCE_CORRECTION") != NULL)
	{
		sscanf(c, "%*s\t%s", GLASS_FILE_FOR_BH_FORCE_CORRECTION);
	}
	if(strstr(c, "RADIAL_BH_FORCE_TABLE_SIZE") != NULL)
	{
		sscanf(c, "%*s\t%i", &RADIAL_BH_FORCE_TABLE_SIZE);
		if(RADIAL_BH_FORCE_TABLE_SIZE < 5)
		{
			printf("Error: RADIAL_BH_FORCE_TABLE_SIZE < 5. It is set to 5.\n");
			RADIAL_BH_FORCE_TABLE_SIZE = 5;
		}
	}
	if(strstr(c, "RADIAL_BH_FORCE_TABLE_ITERATION") != NULL)
	{
		sscanf(c, "%*s\t%i", &RADIAL_BH_FORCE_TABLE_ITERATION);
		if(RADIAL_BH_FORCE_TABLE_ITERATION < 1)
		{
			printf("Error: RADIAL_BH_FORCE_TABLE_ITERATION < 1. It is set to 1.\n");
			RADIAL_BH_FORCE_TABLE_ITERATION = 1;
		}
	}
	#endif
}

if(RESTART == 1 && !restart_output_format_valid)
	RESTART = -2;
printf("...done.\n\n");
fclose(param_file);
if(COSMOLOGY == 1 && H0_INDEPENDENT_UNITS == 1 && H0 <= 0.0)
{
	fprintf(stderr, "Error: HubbleConstant must be positive when using Hubble-independent units.\nExiting.\n");
	exit(-1);
}
if(COSMOLOGY == 1)
{
	printf("Cosmological parameters:\n------------------------\nOmega_b\t\t%f\nOmega_lambda\t%f\nOmega_m\t\t%f\nOmega_r\t\t%f\nOmega_dm\t%f\nOmega_k\t\t%f\nH0\t\t%f(km/s)/Mpc\na_start\t\t%.14f\t(z_start = %f)\n",Omega_b, Omega_lambda, Omega_m, Omega_r, Omega_m-Omega_b, 1-Omega_m-Omega_lambda-Omega_r, H0*UNIT_V, a_start, (1.0/a_start - 1.0));
	#if !defined(COSMOPARAM) || COSMOPARAM==0
	printf("\n");
	#elif COSMOPARAM==1
	printf("w0\t\t%f\n\n",w0);
	#elif COSMOPARAM==2
	printf("w0\t\t%f\nwa\t\t%f\n\n",w0,wa);
	#elif COSMOPARAM==-1
	printf("Expansion history file\t%s\n\n",EXPANSION_FILE);
	if (INTERPOLATION_ORDER<1 || INTERPOLATION_ORDER>3)
	{
		printf("Warning: Interpolation order is set to a non-defined value. Setting linear interpolation.\n");
		INTERPOLATION_ORDER = 1;
	}
	printf("Order of interpolation\t%i\n\n",INTERPOLATION_ORDER);
	#endif
	//Converting the Gy inputs into internal units
	h_min /= UNIT_T;
	h_max /= UNIT_T;
	char dist_unit[6];
	if(H0_INDEPENDENT_UNITS==0)
	{
		(void)strncpy(dist_unit, "Mpc  ", sizeof(dist_unit));
	}
	else
	{
		(void)strncpy(dist_unit, "Mpc/h", sizeof(dist_unit));
	}
	if(COMOVING_INTEGRATION==0 && a_max==1.0)
		printf("\nWarning: The maximal simulation time is set 1.0Gy. Usually, the final scalefactor is set to 1. Are you sure that this is what you want?\n\n\n");
	printf("The parameters of the simulation:\n---------------------------------\nBoundary condition\t\t%i\n",IS_PERIODIC);
	if(COMOVING_INTEGRATION==1)
	{
		if(IS_PERIODIC==0)
		{
			printf("Simulation radius\t\t%f %s\n",Rsim,dist_unit);
		}
		else
		{
			#if defined(PERIODIC)
			printf("Linear box size\t\t\t%f %s\n",L,dist_unit);
			#elif defined(PERIODIC_Z)
			printf("Simulation radius\t\t%f %s\nLinear box size\t\t\t%f %s\n",Rsim,dist_unit,L,dist_unit);
			#elif defined(POINCARE_DODECAHEDRAL)
			printf("PDS curvature radius\t\t%f %s\nSimulation radius\t\t%f %s\n",(double)PDS_R_CURV,dist_unit,Rsim,dist_unit);
			#endif
		}
		printf("Maximal scale factor\t\t%f\nAccuracy parameter\t\t%.10f\nMinimal timestep length\t\t%.10f Gy\nMaximal timestep length\t\t%.10f Gy\nInitial conditions\t\t%s\nOutput directory\t\t%s\nComoving integration\t\t%i\n",a_max,ACC_PARAM,h_min*UNIT_T,h_max*UNIT_T,IC_FILE,OUT_DIR,COMOVING_INTEGRATION);
	}
	else
	{
		if(IS_PERIODIC==0)
		{
			printf("Simulation radius\t\t%f %s\n",Rsim,dist_unit);
		}
		else
		{
			#if defined(PERIODIC)
			printf("Linear box size\t\t\t%f %s\n",L,dist_unit);
			#elif defined(PERIODIC_Z)
			printf("Simulation radius\t\t%f %s\nLinear box size\t\t\t%f %s\n",Rsim,dist_unit,L,dist_unit);
			#elif defined(POINCARE_DODECAHEDRAL)
			printf("PDS curvature radius\t\t%f %s\nSimulation radius\t\t%f %s\n",(double)PDS_R_CURV,dist_unit,Rsim,dist_unit);
			#endif
		}
		printf("Maximal simulation time\t\t%f Gy\nAccuracy parameter\t\t%.10f\nMinimal timestep length\t\t%.10f Gy\nMaximal timestep length\t\t%.10f Gy\nInitial conditions\t\t%s\nOutput directory\t\t%s\nComoving integration\t\t%i\n",a_max,ACC_PARAM,h_min*UNIT_T,h_max*UNIT_T,IC_FILE,OUT_DIR,COMOVING_INTEGRATION);
	}
}
else
{
	printf("Non-cosmological simulation.\n");
	printf("The parameters of the simulation:\n---------------------------------\nBoundary condition\t\t%i\nBox size\t\t\t%f\na_max\t\t\t\t%f\nParticleRadi\t\t\t%f\nAccuracy parameter\t\t%f\nMinimal timestep length\t\t%f\nInitial conditions\t\t%s\nOutput directory\t\t%s\n",IS_PERIODIC,L,a_max,ParticleRadi,ACC_PARAM,h_min,IC_FILE,OUT_DIR);
}
#ifdef PERIODIC_Z
if(IS_PERIODIC >= 2)
{
	#if defined(PERIODIC_Z_NOLOOKUP)
	printf("Radial force accuracy\t\t%i\n",RADIAL_FORCE_ACCURACY);
	printf("Radial force table size\t\t%i\n",RADIAL_FORCE_TABLE_SIZE);
	printf("Number of images in z direction\t%i\n",2*IS_PERIODIC+1);
	#endif
}
else
{
	printf("Radial force accuracy\t\t%i\n",RADIAL_FORCE_ACCURACY);
	printf("Radial force table size\t\t%i\n",RADIAL_FORCE_TABLE_SIZE);
	printf("Warning: Quasi-periodic boundary conditions only in the z direction.\n         Using only one periodic image in this geometry can easily cause inaccurate forces.\n");
}
#endif
#if defined(POINCARE_DODECAHEDRAL)
if(PDS_R_CURV <= 0.0)
{
	fprintf(stderr, "Error: PDS_R_CURV must be set to a positive value in the parameter file when using POINCARE_DODECAHEDRAL topology.\nExiting.\n");
	exit(-1);
}
if(COSMOLOGY == 1 && H0_INDEPENDENT_UNITS == 1)
{
	PDS_R_CURV /= (H0*UNIT_V/100.0);
}
printf("PDS curvature radius\t\t%.6g Mpc\n", (double)PDS_R_CURV);
if(COSMOLOGY == 1)
{
	// The PDS is the quotient of a *closed* 3-sphere, so a self-consistent background
	// must be positively curved: Omega_k < 0 with R_curv = (c/H0)/sqrt(|Omega_k|).
	// Warn loudly (rather than exit) when the declared geometry and the declared
	// background disagree -- the simulated topology is then decorative with respect
	// to the expansion history, which is a legitimate numerical experiment but must
	// be a deliberate choice, not an accident.
	double omega_k_par = 1.0 - Omega_m - Omega_lambda - Omega_r;
	double hubble_dist = 299792.458 / (H0 * UNIT_V);          // c/H0 in Mpc
	if(omega_k_par >= -1e-9)
	{
		printf("\n*** WARNING: PDS geometry / background cosmology are inconsistent. ***\n");
		printf("    Omega_m + Omega_lambda + Omega_r = %.6f  =>  Omega_k = %+.3e (flat or open),\n",
		       Omega_m + Omega_lambda + Omega_r, omega_k_par);
		printf("    but POINCARE_DODECAHEDRAL declares a finite curvature radius of %.6g Mpc,\n",
		       (double)PDS_R_CURV);
		printf("    which requires a CLOSED background: Omega_k = -(c/H0/R_curv)^2 = %+.4f\n",
		       -(hubble_dist/(double)PDS_R_CURV)*(hubble_dist/(double)PDS_R_CURV));
		printf("    (c/H0 = %.6g Mpc).  The expansion history will be integrated as if\n", hubble_dist);
		printf("    Omega_k = %+.3e, so the topology does not back-react on the background.\n", omega_k_par);
		printf("*** Continuing anyway. ***\n\n");
	}
	else
	{
		double r_curv_implied = hubble_dist / sqrt(-omega_k_par);
		double rel = fabs(r_curv_implied - (double)PDS_R_CURV) / (double)PDS_R_CURV;
		printf("Implied curvature radius\t%.6g Mpc  (from Omega_k = %+.6f)\n",
		       r_curv_implied, omega_k_par);
		if(rel > 0.01)
		{
			printf("\n*** WARNING: PDS_R_CURV disagrees with the background curvature. ***\n");
			printf("    PDS_R_CURV = %.6g Mpc, but Omega_k = %+.6f implies %.6g Mpc (%.1f%% off).\n",
			       (double)PDS_R_CURV, omega_k_par, r_curv_implied, 100.0*rel);
			printf("*** Continuing anyway. ***\n\n");
		}
	}
}
#endif
#if defined(USE_BH) && !defined(PERIODIC) && !defined(POINCARE_DODECAHEDRAL)
	printf("Radial BH force correction\t%i\n",RADIAL_BH_FORCE_CORRECTION);
	if(RADIAL_BH_FORCE_CORRECTION==1)
	{
		printf("Glass file for BH correction\t%s\n",GLASS_FILE_FOR_BH_FORCE_CORRECTION);
		printf("Radial BH force table size\t%i\n",RADIAL_BH_FORCE_TABLE_SIZE);
		#if defined(RANDOMIZE_BH)
			printf("BH force correction iterations\t%i\n",RADIAL_BH_FORCE_TABLE_ITERATION);
		#endif
	}
#elif defined(USE_BH) && (defined(PERIODIC) || defined(POINCARE_DODECAHEDRAL))
	if(RADIAL_BH_FORCE_CORRECTION == 1)
		fprintf(stderr, "Warning: radial BH force correction is not used for this closed topology; ignoring it.\n");
#endif
printf("Wall-clock time limit\t\t%.2f h\n", TIME_LIMIT_IN_MINS/60.0);
if(COSMOLOGY==1)
{
	printf("H independent units\t\t%i\n", H0_INDEPENDENT_UNITS);
	if(H0_INDEPENDENT_UNITS==1)
	{
		L /= (H0*UNIT_V/100.0); //Converting the box size to Mpc from Mpc/h
		Rsim /= (H0*UNIT_V/100.0); //Converting the simulation radius to Mpc from Mpc/h
		ParticleRadi /= (H0*UNIT_V/100.0); //Converting the particle radii to Mpc from Mpc/h
	}
}
else
{
	H0_INDEPENDENT_UNITS=0; //Using H0 independent units in non-cosmological simulations makes no sense.
}
if(N_snapshot != 0)
{
	printf("Initial snapshot ID number:\t%u\n", N_snapshot);
}
printf("\n");
Hubble_param = 0.0;
return;
}
