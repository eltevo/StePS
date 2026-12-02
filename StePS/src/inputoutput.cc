/********************************************************************************/
/*  StePS - STEreographically Projected cosmological Simulations                */
/*    Copyright (C) 2017-2025 Gabor Racz                                        */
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
#include <stdlib.h>
#include <iostream>
#include <cstring>
#include <math.h>
#include <algorithm>
#include <vector>
#include <fstream>
#include <string>
#include <iterator>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <dirent.h>
#include <cerrno>
#include <climits>
#include <cctype>
#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>
#include "mpi.h"
#include "global_variables.h"

#ifdef HAVE_HDF5
#include <hdf5.h>

void write_header_attributes_in_hdf5(hid_t handle);

static void check_hdf5_write(herr_t status, const char *filename)
{
	if(status < 0)
	{
		fprintf(stderr, "Error: cannot write HDF5 data to %s.\n", filename);
		abort();
	}
}

static void check_hdf5_read(herr_t status, const char *filename)
{
	if(status < 0)
	{
		fprintf(stderr, "Error: cannot read HDF5 data from %s.\n", filename);
		abort();
	}
}
#endif

//Functions for reading GADGET2 format IC
int gadget_format_conversion(bool allocate_memory);
int load_snapshot(char *fname, int files);
int allocate_memory(void);
int reordering(void);

static bool path_has_type(const char *path, mode_t type)
{
	struct stat path_stat;
	return stat(path, &path_stat) == 0 && (path_stat.st_mode & S_IFMT) == type;
}

int file_exist(char *file_name)
{
	return path_has_type(file_name, S_IFREG);
}

int dir_exist(char *dir_name)
{
	return path_has_type(dir_name, S_IFDIR);
}

bool restart_finite(double value)
{
	uint64_t bits;
	static_assert(sizeof(bits) == sizeof(value), "double must be 64-bit");
	memcpy(&bits, &value, sizeof(bits));
	return (bits & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
}

static bool snapshot_name(const char *name, const char *prefix, const char *suffix,
                          unsigned long long &number)
{
	size_t prefix_len = strlen(prefix), suffix_len = strlen(suffix), len = strlen(name);
	if(len <= prefix_len + suffix_len || strncmp(name, prefix, prefix_len) != 0 ||
	   strcmp(name + len - suffix_len, suffix) != 0)
		return false;
	const char *digits = name + prefix_len;
	const char *end = name + len - suffix_len;
	const char *restart_suffix = strstr(digits, "_restart_");
	if(restart_suffix && strcmp(suffix, ".dat") == 0)
	{
		const char *serial = restart_suffix + strlen("_restart_");
		if(serial == end)
			return false;
		for(const char *p = serial; p < end; ++p)
			if(!isdigit((unsigned char)*p))
				return false;
		end = restart_suffix;
	}
	if(*digits == '-' && strcmp(suffix, ".dat") == 0)
		++digits;
	if(digits == end)
		return false;
	for(const char *p = digits; p != end; ++p)
		if(!isdigit((unsigned char)*p))
			return false;
	errno = 0;
	char *parsed_end;
	number = strtoull(digits, &parsed_end, 10);
	return errno == 0 && parsed_end == end;
}

static bool read_ascii_restart_header(const std::string &path, double &time,
                                      double &scale, long long &cone_count, bool validate_particles)
{
	FILE *file = fopen(path.c_str(), "r");
	if(!file)
		return false;
	char line[1024], extra;
	int particles;
	bool valid = fgets(line, sizeof(line), file) &&
		sscanf(line, "# StePS snapshot: time_internal=%lf a=%lf cone_count=%lld particles=%d %c",
		       &time, &scale, &cone_count, &particles, &extra) == 4 && particles > 0;
	long long lines = 0;
	while(validate_particles && valid && fgets(line, sizeof(line), file))
	{
		double columns[7];
		if(sscanf(line, "%lf %lf %lf %lf %lf %lf %lf %c", &columns[0], &columns[1],
		          &columns[2], &columns[3], &columns[4], &columns[5], &columns[6], &extra) != 7)
			valid = false;
		for(int i = 0; valid && i < 7; ++i)
			valid = restart_finite(columns[i]);
		++lines;
	}
	valid = valid && !ferror(file) && (!validate_particles || lines == particles) && cone_count <= particles;
	fclose(file);
	return valid && restart_finite(time) && restart_finite(scale) &&
	       time >= 0 && scale > 0 && cone_count >= -1;
}

#ifdef HAVE_HDF5
static bool read_scalar_attribute(hid_t group, const char *name, hid_t type, void *value)
{
	hid_t attribute = -1;
	H5E_BEGIN_TRY { attribute = H5Aopen(group, name, H5P_DEFAULT); } H5E_END_TRY;
	if(attribute < 0)
		return false;
	hid_t space = H5Aget_space(attribute);
	bool ok = space >= 0 && H5Sget_simple_extent_npoints(space) == 1 &&
	          H5Aread(attribute, type, value) >= 0;
	if(space >= 0) H5Sclose(space);
	H5Aclose(attribute);
	return ok;
}

static bool restart_dataset_shape(hid_t file, const char *name, int particles, int rank, H5T_class_t kind)
{
	hid_t dataset = -1;
	H5E_BEGIN_TRY { dataset = H5Dopen2(file, name, H5P_DEFAULT); } H5E_END_TRY;
	if(dataset < 0)
		return false;
	hid_t space = H5Dget_space(dataset), type = H5Dget_type(dataset);
	hsize_t dims[2] = {0, 0};
	bool ok = space >= 0 && type >= 0 && H5Tget_class(type) == kind &&
	          (kind != H5T_FLOAT || H5Tequal(type, H5T_NATIVE_FLOAT) > 0 ||
	           H5Tequal(type, H5T_NATIVE_DOUBLE) > 0) &&
	          H5Sget_simple_extent_ndims(space) == rank &&
	          H5Sget_simple_extent_dims(space, dims, NULL) >= 0 &&
	          dims[0] == (hsize_t)particles && (rank == 1 || dims[1] == 3);
	if(type >= 0) H5Tclose(type);
	if(space >= 0) H5Sclose(space);
	H5Dclose(dataset);
	return ok;
}

static bool valid_hdf5_restart_snapshot(hid_t file, hid_t header, int cone_count)
{
	hid_t attr = -1;
	H5E_BEGIN_TRY { attr = H5Aopen(header, "NumPart_ThisFile", H5P_DEFAULT); } H5E_END_TRY;
	if(attr < 0)
		return false;
	hid_t space = H5Aget_space(attr);
	int counts[6] = {0};
	bool ok = space >= 0 && H5Sget_simple_extent_npoints(space) == 6 &&
	          H5Aread(attr, H5T_NATIVE_INT, counts) >= 0 && counts[1] > 0 &&
	          (cone_count < 0 || cone_count <= counts[1]);
	if(space >= 0) H5Sclose(space);
	H5Aclose(attr);
	return ok &&
	       restart_dataset_shape(file, "/PartType1/Coordinates", counts[1], 2, H5T_FLOAT) &&
	       restart_dataset_shape(file, "/PartType1/Velocities", counts[1], 2, H5T_FLOAT) &&
	       restart_dataset_shape(file, "/PartType1/Masses", counts[1], 1, H5T_FLOAT) &&
	       restart_dataset_shape(file, "/PartType1/ParticleIDs", counts[1], 1, H5T_INTEGER);
}
#endif

static int recover_restart_timestep(double checkpoint_time, double checkpoint_scale, bool match_time)
{
	std::string path = std::string(OUT_DIR) + "Logfile.dat";
	std::ifstream logfile(path.c_str());
	if(!logfile.is_open())
	{
		if(errno == ENOENT)
		{
			fprintf(stderr, "Warning: restart logfile %s is missing; timestep numbering starts at zero.\n", path.c_str());
			return 0;
		}
		fprintf(stderr, "Error: cannot open restart logfile %s: %s\n", path.c_str(), strerror(errno));
		return -1;
	}

	// Compare at the precision written by Log_write, not the snapshot's full precision.
	char formatted[512];
	int length = snprintf(formatted, sizeof(formatted), "%.15f", match_time ? checkpoint_time : checkpoint_scale);
	if(length < 0 || length >= (int)sizeof(formatted))
	{
		fprintf(stderr, "Error: cannot format the restart checkpoint for logfile matching.\n");
		return -1;
	}
	double target = strtod(formatted, NULL);
	std::string line;
	int count = 0;
	while(std::getline(logfile, line))
	{
		size_t start = line.find_first_not_of(" \t\r");
		if(start == std::string::npos || line[start] == '#' ||
		   (count == 0 && line.compare(start, strlen("Tabulated expansion history from "),
		                               "Tabulated expansion history from ") == 0))
			continue;
		double time, scale;
		if(sscanf(line.c_str(), "%lf %*s %*s %lf", &time, &scale) != 2 ||
		   !restart_finite(time) || !restart_finite(scale))
		{
			fprintf(stderr, "Warning: invalid data in restart logfile %s; timestep numbering starts at zero.\n", path.c_str());
			return 0;
		}
		if(count == INT_MAX)
		{
			fprintf(stderr, "Error: restart timestep count exceeds the supported range.\n");
			return -1;
		}
		++count;
		if((match_time ? time : scale) == target)
			return count;
	}
	if(logfile.bad())
	{
		fprintf(stderr, "Error: cannot read restart logfile %s.\n", path.c_str());
		return -1;
	}
	fprintf(stderr, "Warning: checkpoint not found in restart logfile %s; timestep numbering starts at zero.\n", path.c_str());
	return 0;
}

int prepare_restart()
{
	DIR *dir = opendir(OUT_DIR);
	if(!dir)
	{
		fprintf(stderr, "Error: cannot open restart directory %s: %s\n", OUT_DIR, strerror(errno));
		return -1;
	}
	std::string selected;
	unsigned long long last_number = 0;
	double selected_time = -1, selected_scale = 0;
	long long selected_cone_count = -1;
	struct dirent *entry;
	int read_error = 0;
	while(true)
	{
		errno = 0;
		entry = readdir(dir);
		if(!entry)
		{
			read_error = errno;
			break;
		}
		unsigned long long number;
		bool matches = OUTPUT_FORMAT == 2 ?
			snapshot_name(entry->d_name, "snapshot_", ".hdf5", number) :
			(snapshot_name(entry->d_name, "t", ".dat", number) ||
			 snapshot_name(entry->d_name, "z", ".dat", number));
		if(!matches)
			continue;
		std::string path = std::string(OUT_DIR) + entry->d_name;
		struct stat candidate;
		if(stat(path.c_str(), &candidate) != 0)
		{
			fprintf(stderr, "Error: cannot inspect snapshot %s: %s\n", path.c_str(), strerror(errno));
			closedir(dir);
			return -1;
		}
		if(!S_ISREG(candidate.st_mode))
			continue;
		if(OUTPUT_FORMAT == 2)
		{
			if(selected.empty() || number > last_number)
			{
				selected = path;
				last_number = number;
			}
		}
		else
		{
			double time, scale;
			long long count;
			if(!read_ascii_restart_header(path, time, scale, count, false))
			{
				fprintf(stderr, "Error: ASCII snapshot %s lacks valid restart metadata.\n", path.c_str());
				closedir(dir);
				return -1;
			}
			if(selected.empty() || time > selected_time ||
			   (time == selected_time && count > selected_cone_count))
			{
				selected = path;
				selected_time = time;
				selected_scale = scale;
				selected_cone_count = count;
			}
		}
	}
	closedir(dir);
	if(read_error || selected.empty())
	{
		fprintf(stderr, "Error: cannot find a restart snapshot in %s%s%s.\n", OUT_DIR,
		        read_error ? ": " : "", read_error ? strerror(read_error) : "");
		return -1;
	}
	if(selected.size() >= sizeof(IC_FILE))
	{
		fprintf(stderr, "Error: restart snapshot path is too long.\n");
		return -1;
	}
	if(OUTPUT_FORMAT == 0 &&
	   !read_ascii_restart_header(selected, selected_time, selected_scale, selected_cone_count, true))
	{
		fprintf(stderr, "Error: incomplete or invalid ASCII restart snapshot %s.\n", selected.c_str());
		return -1;
	}
	restart_has_time = true;
	double checkpoint_log_time = selected_time * UNIT_T;
	if(OUTPUT_FORMAT == 2)
	{
#ifdef HAVE_HDF5
		if(last_number >= UINT_MAX)
		{
			fprintf(stderr, "Error: restart snapshot number is too large.\n");
			return -1;
		}
		hid_t file = -1, header = -1;
		H5E_BEGIN_TRY {
			file = H5Fopen(selected.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
			if(file >= 0) header = H5Gopen2(file, "/Header", H5P_DEFAULT);
		} H5E_END_TRY;
		double header_time = 0;
		int cone_count = -1;
		bool ok = header >= 0 && read_scalar_attribute(header, "Time", H5T_NATIVE_DOUBLE, &header_time);
		bool has_time = header >= 0 && read_scalar_attribute(header, "StePS_TimeInternal", H5T_NATIVE_DOUBLE, &selected_time);
		bool has_count = header >= 0 && read_scalar_attribute(header, "StePS_ConeCount", H5T_NATIVE_INT, &cone_count);
		ok = ok && valid_hdf5_restart_snapshot(file, header, has_count ? cone_count : -1);
		if(header >= 0) H5Gclose(header);
		if(file >= 0) H5Fclose(file);
		if(!ok || !restart_finite(header_time) || (has_time && (!restart_finite(selected_time) || selected_time < 0)) ||
		   (REDSHIFT_CONE == 1 && (!has_count || cone_count < 0)))
		{
			fprintf(stderr, "Error: invalid or missing restart metadata in %s.\n", selected.c_str());
			return -1;
		}
		selected_cone_count = has_count ? cone_count : -1;
		if(COSMOLOGY == 1 && COMOVING_INTEGRATION == 1)
		{
			selected_scale = header_time;
			restart_has_time = has_time;
		}
		else
		{
			selected_scale = 1;
			if(!has_time)
				selected_time = header_time / UNIT_T;
		}
		checkpoint_log_time = has_time ? selected_time * UNIT_T : header_time;
		N_snapshot = (unsigned int)last_number + 1;
#else
		fprintf(stderr, "Error: HDF5 restart requires HDF5 support.\n");
		return -1;
#endif
	}
	if(!restart_finite(selected_scale) || selected_scale <= 0 ||
	   (restart_has_time && (!restart_finite(selected_time) || selected_time < 0)) ||
	   (REDSHIFT_CONE == 1 && selected_cone_count < 0))
	{
		fprintf(stderr, "Error: invalid restart state in %s.\n", selected.c_str());
		return -1;
	}
	t = recover_restart_timestep(checkpoint_log_time, selected_scale, restart_has_time);
	if(t < 0)
		return -1;
	memcpy(IC_FILE, selected.c_str(), selected.size() + 1);
	IC_FORMAT = OUTPUT_FORMAT;
	a_start = selected_scale;
	a_prev = COSMOLOGY == 1 ? a_start : 1;
	restart_time = selected_time;
	restart_cone_count = selected_cone_count;
	printf("Restarting from %s (a=%.17g).\n", IC_FILE, a_start);
	return 0;
}

static bool record_cone_id(unsigned long long id)
{
	if(id >= (unsigned long long)N || IN_CONE[id])
		return false;
	IN_CONE[id] = true;
	return true;
}

static bool make_restart_temp(const std::string &path, mode_t mode, std::string &temporary)
{
	std::string pattern = path + ".restart.XXXXXX";
	std::vector<char> name(pattern.begin(), pattern.end());
	name.push_back('\0');
	int fd = mkstemp(name.data());
	if(fd < 0)
		return false;
	int mode_result = fchmod(fd, mode & 07777);
	int close_result = close(fd);
	if(mode_result != 0 || close_result != 0)
	{
		remove(name.data());
		return false;
	}
	temporary = name.data();
	return true;
}

#ifdef HAVE_HDF5
static bool hdf5_ids(hid_t file, const char *path, hsize_t count, bool snapshot)
{
	hid_t dataset = H5Dopen2(file, path, H5P_DEFAULT);
	if(dataset < 0)
		return false;
	hid_t space = H5Dget_space(dataset);
	hsize_t dims[1];
	bool ok = space >= 0 && H5Sget_simple_extent_ndims(space) == 1 &&
	          H5Sget_simple_extent_dims(space, dims, NULL) >= 0 && dims[0] == (hsize_t)N &&
	          count <= dims[0];
	const hsize_t block_size = 4096;
	std::vector<unsigned long long> ids(block_size);
	for(hsize_t offset = 0; ok && offset < count; offset += block_size)
	{
		hsize_t size = std::min(block_size, count - offset);
		hid_t memory = H5Screate_simple(1, &size, NULL);
		ok = memory >= 0 && H5Sselect_hyperslab(space, H5S_SELECT_SET, &offset, NULL, &size, NULL) >= 0 &&
		     H5Dread(dataset, H5T_NATIVE_ULLONG, memory, space, H5P_DEFAULT, ids.data()) >= 0;
		if(memory >= 0) H5Sclose(memory);
		for(hsize_t i = 0; ok && i < size; ++i)
			ok = snapshot ? ids[i] == offset + i : record_cone_id(ids[i]);
	}
	if(space >= 0) H5Sclose(space);
	H5Dclose(dataset);
	return ok;
}

static bool clear_hdf5_cone_tail(hid_t file, const char *name, int rank, hsize_t count)
{
	hid_t dataset = H5Dopen2(file, name, H5P_DEFAULT);
	if(dataset < 0)
		return false;
	hid_t space = H5Dget_space(dataset);
	hsize_t dims[2] = {0, 0};
	bool ok = space >= 0 && H5Sget_simple_extent_ndims(space) == rank &&
	          H5Sget_simple_extent_dims(space, dims, NULL) >= 0 && dims[0] == (hsize_t)N &&
	          (rank == 1 || dims[1] == 3) && count <= dims[0];
	const hsize_t block_size = 4096;
	std::vector<double> zeros(block_size * (rank == 2 ? 3 : 1), 0);
	std::vector<unsigned long long> zero_ids(block_size, 0);
	bool ids = strcmp(name, "/PartType1/ParticleIDs") == 0;
	for(hsize_t offset = count; ok && offset < dims[0]; offset += block_size)
	{
		hsize_t start[2] = {offset, 0};
		hsize_t size[2] = {std::min(block_size, dims[0] - offset), 3};
		hid_t memory = H5Screate_simple(rank, size, NULL);
		ok = memory >= 0 && H5Sselect_hyperslab(space, H5S_SELECT_SET, start, NULL, size, NULL) >= 0 &&
		     H5Dwrite(dataset, ids ? H5T_NATIVE_ULLONG : H5T_NATIVE_DOUBLE, memory, space,
		              H5P_DEFAULT, ids ? (const void *)zero_ids.data() : (const void *)zeros.data()) >= 0;
		if(memory >= 0) H5Sclose(memory);
	}
	if(space >= 0) H5Sclose(space);
	H5Dclose(dataset);
	return ok;
}
#endif

int restore_restart_cone()
{
	if(restart_cone_count < 0 || restart_cone_count > N)
	{
		fprintf(stderr, "Error: checkpoint has an invalid cone particle count.\n");
		return -1;
	}
#ifdef HAVE_HDF5
	if(OUTPUT_FORMAT == 2)
	{
		hid_t snapshot = H5Fopen(IC_FILE, H5F_ACC_RDONLY, H5P_DEFAULT);
		bool ids_ok = snapshot >= 0 && hdf5_ids(snapshot, "/PartType1/ParticleIDs", N, true);
		if(snapshot >= 0) H5Fclose(snapshot);
		if(!ids_ok)
		{
			fprintf(stderr, "Error: snapshot particle IDs do not match particle order.\n");
			return -1;
		}
	}
#endif
	std::string path = std::string(OUT_DIR) + (OUTPUT_FORMAT == 0 ? "redshift_cone.dat" : "redshift_cone.hdf5");
	struct stat info;
	if(lstat(path.c_str(), &info) != 0)
	{
		if(errno == ENOENT && restart_cone_count == 0)
			return 0;
		fprintf(stderr, "Error: cannot access restart cone %s: %s\n", path.c_str(), strerror(errno));
		return -1;
	}
	if(!S_ISREG(info.st_mode))
	{
		fprintf(stderr, "Error: restart cone %s is not a regular file.\n", path.c_str());
		return -1;
	}
	std::string temporary;
	if(!make_restart_temp(path, info.st_mode, temporary))
	{
		fprintf(stderr, "Error: cannot create temporary cone file for %s.\n", path.c_str());
		return -1;
	}
	bool ok = true;
	if(OUTPUT_FORMAT == 0)
	{
		std::ifstream input(path.c_str());
		std::ofstream output(temporary.c_str(), std::ios::trunc);
		ok = input.is_open() && output.is_open();
		std::string line;
		for(long long i = 0; ok && i < restart_cone_count; ++i)
		{
			ok = (bool)std::getline(input, line);
			std::istringstream row(line);
			double value;
			for(int col = 0; ok && col < 9; ++col)
				ok = (bool)(row >> value);
			unsigned long long id = 0;
			std::string extra;
			ok = ok && (bool)(row >> id) && !(row >> extra) && record_cone_id(id);
			if(ok)
				output << line << '\n';
		}
		output.close();
		ok = ok && !input.bad() && (bool)output;
	}
#ifdef HAVE_HDF5
	else
	{
		std::ifstream input(path.c_str(), std::ios::binary);
		std::ofstream output(temporary.c_str(), std::ios::binary | std::ios::trunc);
		ok = ok && input.is_open() && output.is_open();
		if(ok) output << input.rdbuf();
		output.close();
		ok = ok && !input.bad() && (bool)output;
		hid_t file = ok ? H5Fopen(temporary.c_str(), H5F_ACC_RDWR, H5P_DEFAULT) : -1;
		hid_t header = file >= 0 ? H5Gopen2(file, "/Header", H5P_DEFAULT) : -1;
		int valid_count = -1;
		ok = file >= 0 && header >= 0 &&
		     read_scalar_attribute(header, "StePS_ValidCount", H5T_NATIVE_INT, &valid_count) &&
		     valid_count >= restart_cone_count && valid_count <= N &&
		     hdf5_ids(file, "/PartType1/ParticleIDs", (hsize_t)restart_cone_count, false);
		const char *datasets[] = {"/PartType1/Coordinates", "/PartType1/Velocities",
			"/PartType1/ParticleIDs", "/PartType1/Masses", "/PartType1/ComovingDistances",
			"/PartType1/Redshifts"};
		for(int i = 0; ok && i < 6; ++i)
			ok = clear_hdf5_cone_tail(file, datasets[i], i < 2 ? 2 : 1, (hsize_t)restart_cone_count);
		hid_t attribute = ok ? H5Aopen(header, "StePS_ValidCount", H5P_DEFAULT) : -1;
		int count = (int)restart_cone_count;
		ok = ok && attribute >= 0 && H5Awrite(attribute, H5T_NATIVE_INT, &count) >= 0;
		if(attribute >= 0) H5Aclose(attribute);
		if(header >= 0) H5Gclose(header);
		if(file >= 0 && H5Fclose(file) < 0) ok = false;
		if(ok)
		{
			N_redshiftcone = count;
			HDF5_redshiftcone_firstshell = 0;
		}
	}
#endif
	if(ok && rename(temporary.c_str(), path.c_str()) == 0)
	{
		printf("Restored %lld redshift-cone particles from the checkpoint.\n", restart_cone_count);
		return 0;
	}
	remove(temporary.c_str());
	fprintf(stderr, "Error: cannot safely restore redshift cone %s.\n", path.c_str());
	return -1;
}

#if defined(USE_BH) && !defined(PERIODIC) && !defined(POINCARE_DODECAHEDRAL)
static bool radial_bh_finite(double value)
{
	uint64_t bits;
	static_assert(sizeof(bits) == sizeof(value), "double must be 64-bit");
	memcpy(&bits, &value, sizeof(bits));
	return (bits & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
}

static std::string radial_bh_metadata()
{
	std::ostringstream header;
	header << std::setprecision(17)
	       << "# Radial BH force correction table\n"
	       << "# Geometry ";
	#if defined(PERIODIC_Z)
	header << "S1xR2\n";
	#else
	header << "R3\n";
	#endif
	header << "# Radius " << (double)Rsim << "\n"
	       << "# Theta " << (double)THETA << "\n"
	       << "# Bins " << RADIAL_BH_FORCE_TABLE_SIZE << "\n"
	       << "# Cosmology " << COSMOLOGY << ' ' << H0*UNIT_V << ' ' << Omega_m << ' ' << H0_INDEPENDENT_UNITS << "\n";
	#ifdef RANDOMIZE_BH
	header << "# Randomization " << RANDOMIZE_BH << ' ' << RADIAL_BH_FORCE_TABLE_ITERATION << "\n";
	#else
	header << "# Randomization off\n";
	#endif
	#ifdef PERIODIC_Z
	header << "# Cylinder " << (double)L << ' ' << IS_PERIODIC << ' '
	       << RADIAL_FORCE_TABLE_SIZE << ' ' << RADIAL_FORCE_ACCURACY << "\n";
	#ifdef PERIODIC_Z_NOLOOKUP
	header << "# PeriodicForce real-space\n";
	#elif defined(PERIODIC_Z_RSPACELOOKUP)
	header << "# PeriodicForce real-space-table " << EWALD_INTERPOLATION_ORDER << "\n";
	#else
	header << "# PeriodicForce ewald-table " << EWALD_INTERPOLATION_ORDER << "\n";
	#endif
	#endif
	return header.str();
}

bool load_radial_bh_table(const char* path, int* particle_count)
{
	std::ifstream input(path);
	if (!input) return false;
	std::istringstream expected(radial_bh_metadata());
	std::string line, reference;
	while (std::getline(expected, reference))
		if (!std::getline(input, line) || line != reference) return false;

	if (!std::getline(input, line)) return false;
	std::istringstream count_line(line);
	std::string hash, label, extra;
	int count;
	if (!(count_line >> hash >> label >> count) || hash != "#" ||
	    label != "Particles" || count <= 0 || (count_line >> extra)) return false;
	if (!std::getline(input, line) || line != "# r[Mpc] F_correction[internal units]") return false;

	std::vector<REAL> values(RADIAL_BH_FORCE_TABLE_SIZE);
	for (int i = 0; i < RADIAL_BH_FORCE_TABLE_SIZE; ++i)
	{
		if (!std::getline(input, line)) return false;
		std::istringstream row(line);
		double radius, value;
		const double expected_radius = ((double)i + 0.5) * (double)Rsim / RADIAL_BH_FORCE_TABLE_SIZE;
		if (!(row >> radius >> value) || (row >> extra) ||
		    !radial_bh_finite(radius) || !radial_bh_finite(value) ||
		    radius != expected_radius || fabs(value) > std::numeric_limits<REAL>::max())
			return false;
		values[i] = (REAL)value;
	}
	while (std::getline(input, line))
		if (line.find_first_not_of(" \t\r") != std::string::npos) return false;
	if (input.bad()) return false;
	std::copy(values.begin(), values.end(), RADIAL_BH_FORCE_TABLE);
	*particle_count = count;
	return true;
}

bool save_radial_bh_table(const char* path, int particle_count)
{
	std::string temporary = std::string(path) + ".tmp." + std::to_string((long long)getpid());
	std::ofstream output(temporary.c_str(), std::ios::out | std::ios::trunc);
	if (!output) return false;
	output << radial_bh_metadata() << "# Particles " << particle_count
	       << "\n# r[Mpc] F_correction[internal units]\n" << std::setprecision(17);
	for (int i = 0; i < RADIAL_BH_FORCE_TABLE_SIZE; ++i)
	{
		if (!radial_bh_finite((double)RADIAL_BH_FORCE_TABLE[i]))
		{
			output.close();
			remove(temporary.c_str());
			return false;
		}
		output << ((double)i + 0.5) * (double)Rsim / RADIAL_BH_FORCE_TABLE_SIZE
		       << '\t' << (double)RADIAL_BH_FORCE_TABLE[i] << '\n';
	}
	output.close();
	if (!output || rename(temporary.c_str(), path) != 0)
	{
		remove(temporary.c_str());
		return false;
	}
	return true;
}
#endif

int measure_N_part_from_ascii_snapshot(char * filename)
{
	int lines = 0;
	FILE *inputfile = fopen(filename, "r");
	while(EOF != (fscanf(inputfile,"%*[^\n]"), fscanf(inputfile,"%*c")))
		++lines;
	fclose(inputfile);
	return lines;
}

static int snapshot_cone_count()
{
	if(REDSHIFT_CONE != 1)
		return -1;
	int count = 0;
	for(int i = 0; i < N; ++i)
		if(IN_CONE[i])
			++count;
	return count;
}

#if COSMOPARAM==-1
void read_expansion_history(char* filename)
{
	int i,j;
	N_expansion_tab = measure_N_part_from_ascii_snapshot(filename);
	//Allocating memory for the tabulated expansion history
	expansion_tab =(double**) malloc(N_expansion_tab*sizeof(double*));
	for (i = 0; i < N_expansion_tab; i++)
		expansion_tab[i] = (double*)malloc(3*sizeof(double));
	//reading the data from the ASCII file
	FILE *exp_file = fopen(filename, "r");
	printf("\nReading the expansion history from the %s file...\n", filename);
	for(i=0; i<N_expansion_tab; i++)
	{
		//Reading particle coordinates
		for(j=0; j<3; j++)
		{
			fscanf(exp_file, "%lf", &expansion_tab[i][j]);
			if(N_expansion_tab<10)
				printf("%f\t", expansion_tab[i][j]);
			if(j==0)
			{
				expansion_tab[i][j] /= UNIT_T; //converting time from Gy to internal units.
			}
			else if(j==2)
			{
				expansion_tab[i][j] /= UNIT_V; //converting the Hubble parameter from km/s/Mpc to internal units.
			}
		}
		if(N_expansion_tab<10)
			printf("\n");
	}
	fclose(exp_file);
	return;
}
#endif

void read_ascii_ic(FILE *ic_file, int N, bool allocate_memory)
{
	// This function reads the initial conditions from an ASCII file.
	// Input parameters:
	// ic_file: pointer to the input file
	// N: number of particles
	// allocate_memory: if true, allocates memory for the particle data arrays. if false, assumes that the memory is already allocated.
	int i,j;
	if(allocate_memory)
	{
		//Allocating memory for the coordinates
		if(!(x = (REAL*)malloc(3*N*sizeof(REAL))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for x.\n", rank);
			exit(-2);
		}
		//Allocating memory for the velocities
		if(!(v = (REAL*)malloc(3*N*sizeof(REAL))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for v.\n", rank);
			exit(-2);
		}
		//Allocating memory for the forces
		if(!(F = (REAL*)malloc(3*N*sizeof(REAL))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for F.\n", rank);
			exit(-2);
		}
		//Allocating memory for the masses
		if(!(M = (REAL*)malloc(N*sizeof(REAL))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for M.\n", rank);
			exit(-2);
		}
		//Allocating memory for the softening lengths
		if(!(SOFT_LENGTH = (REAL*)malloc(N*sizeof(REAL))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for SOFT_LENGTH.\n", rank);
			exit(-2);
		}
	}
	printf("\nReading IC from the %s file...\n", IC_FILE);
	for(i=0; i<N; i++) //reading
	{
		//Reading particle coordinates
		for(j=0; j<3; j++)
		{
			#ifdef USE_SINGLE_PRECISION
			fscanf(ic_file, "%f", &x[3*i + j]);
			#else
			fscanf(ic_file, "%lf", &x[3*i + j]);
			#endif
			if(N<10)
				printf("%f\t", x[3*i + j]);
		}
		//Reading the velocities
		for(j=0; j<3; j++)
		{
			#ifdef USE_SINGLE_PRECISION
			fscanf(ic_file, "%f", &v[3*i + j]);
			#else
			fscanf(ic_file, "%lf", &v[3*i + j]);
			#endif
			if(N<10)
				printf("%f\t", v[3*i + j]);
		}
		//Reading particle masses
		#ifdef USE_SINGLE_PRECISION
		fscanf(ic_file, "%f", & M[i]);
		#else
		fscanf(ic_file, "%lf", & M[i]);
		#endif
		if(N<10)
			printf("%f\n", M[i]);

	}
	printf("...done.\n\n");
	fclose(ic_file);
	return;
}

int read_OUT_LST()
{
	if(file_exist(OUT_LST) == 0)
	{
		fprintf(stderr, "Error: The %s output list does not exist!\n", OUT_LST);
		return (-1);
	}
	std::ifstream infile(OUT_LST);
    std::vector<double> temp_list;
    double val;

    while (infile >> val) {
        temp_list.push_back(val);
    }
    infile.close();

    size_t size = temp_list.size();

    if (OUTPUT_TIME_VARIABLE == 1) {
        // Allocate space for N + 1 elements
        out_list = (double*)malloc((size + 1) * sizeof(double));
        std::copy(temp_list.begin(), temp_list.end(), out_list);
        
        out_list[size] = 1.0 / a_max - 1.0;
        // Sort the entire range [0, size]
        std::sort(out_list, out_list + size + 1, std::greater<double>());
        out_list_size = (int)size; 
    } 
    else {
        out_list = (double*)malloc(size * sizeof(double));
        std::copy(temp_list.begin(), temp_list.end(), out_list);
        
        std::sort(out_list, out_list + size, std::less<double>());
        out_list_size = (int)size;
        
        for (int i = 0; i < out_list_size; i++) {
            out_list[i] /= UNIT_T;
        }
    }

    if (REDSHIFT_CONE == 1) {
        char BIN_LIST[1038];
        snprintf(BIN_LIST, sizeof(BIN_LIST), "%s_rlimits", OUT_LST);

		if(file_exist(BIN_LIST) == 0)
		{
			fprintf(stderr, "Error: The %s file does not exist!\n", BIN_LIST);
			return (-1);
		}

        std::ifstream in_bin_file(BIN_LIST);
        std::vector<double> temp_bins;
        while (in_bin_file >> val) {
            temp_bins.push_back(val);
        }
        in_bin_file.close();

        size_t bin_size = temp_bins.size();
        r_bin_limits = (double*)malloc(bin_size * sizeof(double));
        std::copy(temp_bins.begin(), temp_bins.end(), r_bin_limits);

        std::sort(r_bin_limits, r_bin_limits + bin_size, std::greater<double>());

        if ((int)bin_size - 1 != out_list_size) {
            fprintf(stderr, "Error: The number of redshift bins (=%i) and radial bins (=%i) are not equal!\n", 
                    (int)bin_size - 1, out_list_size);
            return -1;
        }
    }
    return 0;
}

void write_redshift_cone(REAL *x, REAL *v, double *limits, int z_index, int delta_z_index, int ALL)
{
	//Writing out the redshift cone
	char filename[0x400];
	int i, j;
	int COUNT=0;
	double COMOVING_DISTANCE, z_write;
	z_write = out_list[z_index];
	REAL H0_dimless;
	if(H0_INDEPENDENT_UNITS != 0)
	{
		 H0_dimless = H0*UNIT_V/100.0;
	}
	else
	{
		H0_dimless = 1.0;
	}
	if(OUTPUT_FORMAT == 0)
		if(snprintf(filename, sizeof(filename), "%sredshift_cone.dat", OUT_DIR) < 0)
		{
			fprintf(stderr, "Error: The output file name truncated.\nAborting.\n");
			abort();
		}
	#ifdef HAVE_HDF5
	if(OUTPUT_FORMAT == 2)
		if(snprintf(filename, sizeof(filename), "%sredshift_cone.hdf5", OUT_DIR) < 0)
		{
			fprintf(stderr, "Error: The output file name truncated.\nAborting.\n");
			abort();
		}
	#endif
	if(ALL == 0)
		printf("Saving: z=%f:\t%fMpc<Dc<%fMpc bin of the\n%s redshift cone.\ndelta_z_index = %i\n",out_list[z_index], limits[z_index+1], limits[z_index-delta_z_index+1], filename, delta_z_index);
	else
		printf("Saving: z=%f:\tDc<%fMpc\n%s\n redshift cone.\n", t_next, limits[z_index-delta_z_index+1], filename);
	if(OUTPUT_FORMAT == 0)
	{
		FILE *redshiftcone_file = fopen(filename, "a");
		if(!redshiftcone_file)
		{
			fprintf(stderr, "Error: cannot open redshift cone %s.\n", filename);
			abort();
		}
		if(ALL == 0)
		{
			for(i=0; i<N; i++)
			{
				COMOVING_DISTANCE = sqrt(x[3*i]*x[3*i] + x[3*i+1]*x[3*i+1] +x[3*i+2]*x[3*i+2]);
				if(limits[z_index+1] <= COMOVING_DISTANCE && IN_CONE[i] == false )
				{
					for(j=0; j<3; j++)
					{
						fprintf(redshiftcone_file, "%.16f\t",x[3*i+j]*H0_dimless);
					}
					for(j=0; j<3; j++)
					{
						fprintf(redshiftcone_file, "%.16f\t",v[3*i+j]*UNIT_V); //output units in km/s
					}
					fprintf(redshiftcone_file, "%.16f\t%.16f\t%.16f\t%i\n", M[i]*H0_dimless, COMOVING_DISTANCE, out_list[z_index], i);
					IN_CONE[i] = true;
					COUNT++;
				}
			}
		}
		else
		{
			for(i=0; i<N; i++)
			{
				COMOVING_DISTANCE = sqrt(x[3*i]*x[3*i] + x[3*i+1]*x[3*i+1] +x[3*i+2]*x[3*i+2]);
				if(IN_CONE[i] == false)
				{
					//searching for the proper redshift shell
					j=z_index;
					while(j++)
					{
						if(limits[j] <= COMOVING_DISTANCE)
						{
							z_write = out_list[j];
							break;
						}
					}
					for(j=0; j<3; j++)
					{
						fprintf(redshiftcone_file, "%.16f\t",x[3*i+j]*H0_dimless);
					}
					for(j=0; j<3; j++)
					{
						fprintf(redshiftcone_file, "%.16f\t",v[3*i+j]*UNIT_V); //km/s output
					}
					fprintf(redshiftcone_file, "%.16f\t%.16f\t%.16f\t%i\n", M[i]*H0_dimless, COMOVING_DISTANCE*H0_dimless, z_write, i);
					IN_CONE[i] = true;
					COUNT++;
				}
			}
		}
		int write_error = ferror(redshiftcone_file);
		if(fclose(redshiftcone_file) != 0 || write_error)
		{
			fprintf(stderr, "Error: cannot finish writing redshift cone %s.\n", filename);
			abort();
		}
	}
	#ifdef HAVE_HDF5
	char buf[500];
	REAL bufvec[3];
	unsigned long long int *ID;
	if(!(ID = (unsigned long long int *)malloc(1*sizeof(unsigned long long int))))
	{
		fprintf(stderr, "MPI task %i: failed to allocate memory for ID.\n", rank);
		exit(-2);
	}
	REAL *bufscalar;
	bufscalar = (REAL *)malloc(1*sizeof(REAL));
	int hdf5_rank;
	if(OUTPUT_FORMAT == 2)
	{
		hid_t redshiftcone = 0;
		hid_t hdf5_grp[6]; //group for the data types (only DM are used in this version)
		hid_t headergrp = 0;
		hid_t dataspace_in_file = 0;
		hid_t dataset = 0;
		hid_t datatype = 0;
		hid_t dataspace_memory;
		hsize_t dims[2], count[2], start[2];
		if(HDF5_redshiftcone_firstshell == 1)
		{
			//this is the first shell of the HDF5 format redshift cone.
			//Creating and saving the empty redshiftcone file.
			redshiftcone = H5Fcreate(filename, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
			if(redshiftcone < 0)
			{
				fprintf(stderr, "Error: cannot create redshift cone %s.\n", filename);
				abort();
			}
			//Output file created. Creating the header group, and write the header into the file
			headergrp = H5Gcreate(redshiftcone, "/Header", 0, H5P_DEFAULT,H5P_DEFAULT);
			//This code only uses DM particles, so type=1 (we do this for gadget compatibility)
			int type = 1;
			sprintf(buf, "/PartType%d", type);
			hdf5_grp[type] = H5Gcreate(redshiftcone, buf, 0, H5P_DEFAULT,H5P_DEFAULT);
			write_header_attributes_in_hdf5(headergrp);
			hid_t valid_space = H5Screate(H5S_SCALAR);
			hid_t valid_attribute = H5Acreate2(headergrp, "StePS_ValidCount", H5T_NATIVE_INT,
			                                    valid_space, H5P_DEFAULT, H5P_DEFAULT);
			int valid_count = 0;
			if(valid_space < 0 || valid_attribute < 0 ||
			   H5Awrite(valid_attribute, H5T_NATIVE_INT, &valid_count) < 0)
			{
				fprintf(stderr, "Error: cannot initialize cone particle count in %s.\n", filename);
				abort();
			}
			H5Aclose(valid_attribute);
			H5Sclose(valid_space);
			//header written.
			//Creating dataspace for the particle positions
			dims[0] = N;
			dims[1] = 3; //hdf5_rank = 2 [if dims[1] = 1: 1; else: 2]
			hdf5_rank = 2;
			#ifdef USE_SINGLE_PRECISION
				datatype = H5Tcopy(H5T_NATIVE_FLOAT); //coordinates saved as float
			#else
				datatype = H5Tcopy(H5T_NATIVE_DOUBLE); //coordinates saved as double
			#endif
			strcpy(buf, "Coordinates");
			dataspace_in_file = H5Screate_simple(hdf5_rank, dims, NULL);
			dataset = H5Dcreate(hdf5_grp[type], buf, datatype, dataspace_in_file, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
			H5Dclose(dataset);
			H5Sclose(dataspace_in_file);
			H5Tclose(datatype);
			//Creating dataspace for the particle velocities
			dims[0] = N;
			dims[1] = 3; //hdf5_rank = 2 [if dims[1] = 1: 1; else: 2]
			hdf5_rank = 2;
			#ifdef USE_SINGLE_PRECISION
				datatype = H5Tcopy(H5T_NATIVE_FLOAT); //Velocities saved as float
			#else
				datatype = H5Tcopy(H5T_NATIVE_DOUBLE); //Velocities saved as double
			#endif
			strcpy(buf, "Velocities");
			dataspace_in_file = H5Screate_simple(hdf5_rank, dims, NULL);
			dataset = H5Dcreate(hdf5_grp[type], buf, datatype, dataspace_in_file, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
			H5Dclose(dataset);
			H5Sclose(dataspace_in_file);
			H5Tclose(datatype);
			//Creating dataspace for the particle IDs
			dims[0] = N;
			dims[1] = 1; //hdf5_rank = 2 [if dims[1] = 1: 1; else: 2]
			hdf5_rank = 1;
			datatype = H5Tcopy(H5T_NATIVE_UINT64); //IDs are saved as unsigned 64 bit ints
			strcpy(buf, "ParticleIDs");
			dataspace_in_file = H5Screate_simple(hdf5_rank, dims, NULL);
			dataset = H5Dcreate(hdf5_grp[type], buf, datatype, dataspace_in_file, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
			H5Dclose(dataset);
			H5Sclose(dataspace_in_file);
			H5Tclose(datatype);
			//Creating dataspace for the particle Masses
			dims[0] = N;
			dims[1] = 1; //hdf5_rank = 2 [if dims[1] = 1: 1; else: 2]
			hdf5_rank = 1;
			#ifdef USE_SINGLE_PRECISION
				datatype = H5Tcopy(H5T_NATIVE_FLOAT); //Masses saved as float
			#else
				datatype = H5Tcopy(H5T_NATIVE_DOUBLE); //Masses saved as double
			#endif
			strcpy(buf, "Masses");
			dataspace_in_file = H5Screate_simple(hdf5_rank, dims, NULL);
			dataset = H5Dcreate(hdf5_grp[type], buf, datatype, dataspace_in_file, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
			H5Dclose(dataset);
			H5Sclose(dataspace_in_file);
			H5Tclose(datatype);
			//Creating dataspace for the particle Comoving distance
			dims[0] = N;
			dims[1] = 1; //hdf5_rank = 2 [if dims[1] = 1: 1; else: 2]
			hdf5_rank = 1;
			#ifdef USE_SINGLE_PRECISION
				datatype = H5Tcopy(H5T_NATIVE_FLOAT); //Masses saved as float
			#else
				datatype = H5Tcopy(H5T_NATIVE_DOUBLE); //Masses saved as double
			#endif
			strcpy(buf, "ComovingDistances");
			dataspace_in_file = H5Screate_simple(hdf5_rank, dims, NULL);
			dataset = H5Dcreate(hdf5_grp[type], buf, datatype, dataspace_in_file, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
			H5Dclose(dataset);
			H5Sclose(dataspace_in_file);
			H5Tclose(datatype);
			//Creating dataspace for the particle redshifts
			dims[0] = N;
			dims[1] = 1; //hdf5_rank = 2 [if dims[1] = 1: 1; else: 2]
			hdf5_rank = 1;
			#ifdef USE_SINGLE_PRECISION
				datatype = H5Tcopy(H5T_NATIVE_FLOAT); //Masses saved as float
			#else
				datatype = H5Tcopy(H5T_NATIVE_DOUBLE); //Masses saved as double
			#endif
			strcpy(buf, "Redshifts");
			dataspace_in_file = H5Screate_simple(hdf5_rank, dims, NULL);
			dataset = H5Dcreate(hdf5_grp[type], buf, datatype, dataspace_in_file, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
			H5Dclose(dataset);
			H5Sclose(dataspace_in_file);
			H5Tclose(datatype);

			H5Gclose(hdf5_grp[type]);
			H5Gclose(headergrp);
			H5Fclose(redshiftcone);
			HDF5_redshiftcone_firstshell = 0;
		}
		//Opening the redshiftcone.hdf5 file
		redshiftcone = H5Fopen(filename, H5F_ACC_RDWR, H5P_DEFAULT);
		if(redshiftcone < 0)
		{
			fprintf(stderr, "Error: cannot open redshift cone %s.\n", filename);
			abort();
		}
		if(ALL == 0)
		{
			for(i=0; i<N; i++)
			{
				COMOVING_DISTANCE = sqrt(x[3*i]*x[3*i] + x[3*i+1]*x[3*i+1] +x[3*i+2]*x[3*i+2]);
				if(limits[z_index+1] <= COMOVING_DISTANCE && IN_CONE[i] == false )
				{
					//writing out the i-th particle's coordiate vector
					dataset = H5Dopen2(redshiftcone, "/PartType1/Coordinates", H5P_DEFAULT);
					dataspace_in_file = H5Dget_space(dataset);
					datatype =  H5Dget_type(dataset);
					dims[0] = 1;
					dims[1] = 3; //hdf5_rank = 2 [if dims[1] = 1: 1; else: 2]
					hdf5_rank = 2;
					start[0] = N_redshiftcone;
					start[1] = 0;
					count[0] = 1;
					count[1] = 3;
					dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
					bufvec[0] = x[3*i]*H0_dimless;
					bufvec[1] = x[3*i+1]*H0_dimless;
					bufvec[2] = x[3*i+2]*H0_dimless;
					H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
					check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, bufvec), filename);
					H5Dclose(dataset);
					H5Sclose(dataspace_memory);
					H5Sclose(dataspace_in_file);
					H5Tclose(datatype);

					//writing out the i-th particle's velocity vector
					dataset = H5Dopen2(redshiftcone, "/PartType1/Velocities", H5P_DEFAULT);
					dataspace_in_file = H5Dget_space(dataset);
					datatype =  H5Dget_type(dataset);
					dims[0] = 1;
					dims[1] = 3; //hdf5_rank = 2 [if dims[1] = 1: 1; else: 2]
					hdf5_rank = 2;
					start[0] = N_redshiftcone;
					start[1] = 0;
					count[0] = 1;
					count[1] = 3;
					dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
					bufvec[0] = v[3*i]*(REAL)UNIT_V;
					bufvec[1] = v[3*i+1]*(REAL)UNIT_V;
					bufvec[2] = v[3*i+2]*(REAL)UNIT_V;
					H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
					check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, bufvec), filename);
					H5Dclose(dataset);
					H5Sclose(dataspace_memory);
					H5Sclose(dataspace_in_file);
					H5Tclose(datatype);

					//writing out the i-th particle's ID
					dataset = H5Dopen2(redshiftcone, "/PartType1/ParticleIDs", H5P_DEFAULT);
                                        dataspace_in_file = H5Dget_space(dataset);
                                        datatype =  H5Dget_type(dataset);
                                        dims[0] = 1;
                                        dims[1] = 1; //hdf5_rank = 1 [if dims[1] = 1: 1; else: 2]
                                        hdf5_rank = 1;
                                        start[0] = N_redshiftcone;
                                        start[1] = 0;
                                        count[0] = 1;
                                        count[1] = 1;
                                        dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
					ID[0] = i;
                                        H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
                                        check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, ID), filename);
                                        H5Dclose(dataset);
                                        H5Sclose(dataspace_memory);
                                        H5Sclose(dataspace_in_file);
                                        H5Tclose(datatype);

					//writing out the i-th particle's Mass
					dataset = H5Dopen2(redshiftcone, "/PartType1/Masses", H5P_DEFAULT);
					dataspace_in_file = H5Dget_space(dataset);
					datatype =  H5Dget_type(dataset);
					dims[0] = 1;
					dims[1] = 1; //hdf5_rank = 1 [if dims[1] = 1: 1; else: 2]
					hdf5_rank = 1;
					start[0] = N_redshiftcone;
					start[1] = 0;
					count[0] = 1;
					count[1] = 1;
					dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
					bufscalar[0] = M[i]*H0_dimless;
					H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
					check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, bufscalar), filename);
					H5Dclose(dataset);
					H5Sclose(dataspace_memory);
					H5Sclose(dataspace_in_file);
					H5Tclose(datatype);

					//writing out the i-th particle's comoving distance from the center
					dataset = H5Dopen2(redshiftcone, "/PartType1/ComovingDistances", H5P_DEFAULT);
					dataspace_in_file = H5Dget_space(dataset);
					datatype =  H5Dget_type(dataset);
					dims[0] = 1;
					dims[1] = 1; //hdf5_rank = 1 [if dims[1] = 1: 1; else: 2]
					hdf5_rank = 1;
					start[0] = N_redshiftcone;
					start[1] = 0;
					count[0] = 1;
					count[1] = 1;
					dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
					bufscalar[0] = COMOVING_DISTANCE*H0_dimless;
					H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
					check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, bufscalar), filename);
					H5Dclose(dataset);
					H5Sclose(dataspace_memory);
					H5Sclose(dataspace_in_file);
					H5Tclose(datatype);

					//writing out the i-th particle's redshift
					dataset = H5Dopen2(redshiftcone, "/PartType1/Redshifts", H5P_DEFAULT);
					dataspace_in_file = H5Dget_space(dataset);
					datatype =  H5Dget_type(dataset);
					dims[0] = 1;
					dims[1] = 1; //hdf5_rank = 1 [if dims[1] = 1: 1; else: 2]
					hdf5_rank = 1;
					start[0] = N_redshiftcone;
					start[1] = 0;
					count[0] = 1;
					count[1] = 1;
					dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
					bufscalar[0] = out_list[z_index];
					H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
					check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, bufscalar), filename);
					H5Dclose(dataset);
					H5Sclose(dataspace_memory);
					H5Sclose(dataspace_in_file);
					H5Tclose(datatype);

					IN_CONE[i] = true;
					N_redshiftcone++;
					COUNT++;
				}
			}
		}
		else
		{
			for(i=0; i<N; i++)
			{
				COMOVING_DISTANCE = sqrt(x[3*i]*x[3*i] + x[3*i+1]*x[3*i+1] +x[3*i+2]*x[3*i+2]);
				if(IN_CONE[i] == false)
				{
					//searching for the proper redshift shell
					j=z_index;
					while(j++)
					{
						if(limits[j] <= COMOVING_DISTANCE)
						{
							z_write = out_list[j];
							break;
						}
					}
					//writing out the i-th particle's coordiate vector
					dataset = H5Dopen2(redshiftcone, "/PartType1/Coordinates", H5P_DEFAULT);
					dataspace_in_file = H5Dget_space(dataset);
					datatype =  H5Dget_type(dataset);
					dims[0] = 1;
					dims[1] = 3; //hdf5_rank = 2 [if dims[1] = 1: 1; else: 2]
					hdf5_rank = 2;
					start[0] = N_redshiftcone;
					start[1] = 0;
					count[0] = 1;
					count[1] = 3;
					dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
					bufvec[0] = x[3*i];
					bufvec[1] = x[3*i+1];
 					bufvec[2] = x[3*i+2];
					H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
					check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, bufvec), filename);
					H5Dclose(dataset);
					H5Sclose(dataspace_memory);
					H5Sclose(dataspace_in_file);
					H5Tclose(datatype);

					//writing out the i-th particle's velocity vector
					dataset = H5Dopen2(redshiftcone, "/PartType1/Velocities", H5P_DEFAULT);
					dataspace_in_file = H5Dget_space(dataset);
					datatype =  H5Dget_type(dataset);
					dims[0] = 1;
 					dims[1] = 3; //hdf5_rank = 2 [if dims[1] = 1: 1; else: 2]
					hdf5_rank = 2;
					start[0] = N_redshiftcone;
					start[1] = 0;
					count[0] = 1;
					count[1] = 3;
					dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
					bufvec[0] = v[3*i]*(REAL)UNIT_V;
					bufvec[1] = v[3*i+1]*(REAL)UNIT_V;
					bufvec[2] = v[3*i+2]*(REAL)UNIT_V;
					H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
					check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, bufvec), filename);
					H5Dclose(dataset);
					H5Sclose(dataspace_memory);
					H5Sclose(dataspace_in_file);
					H5Tclose(datatype);

					//writing out the i-th particle's ID
					dataset = H5Dopen2(redshiftcone, "/PartType1/ParticleIDs", H5P_DEFAULT);
					dataspace_in_file = H5Dget_space(dataset);
					datatype =  H5Dget_type(dataset);
					dims[0] = 1;
					dims[1] = 1; //hdf5_rank = 1 [if dims[1] = 1: 1; else: 2]
					hdf5_rank = 1;
					start[0] = N_redshiftcone;
					start[1] = 0;
					count[0] = 1;
					count[1] = 1;
					dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
					ID[0] = i;
					H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
					check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, ID), filename);
					H5Dclose(dataset);
					H5Sclose(dataspace_memory);
					H5Sclose(dataspace_in_file);
					H5Tclose(datatype);

					//writing out the i-th particle's Mass
					dataset = H5Dopen2(redshiftcone, "/PartType1/Masses", H5P_DEFAULT);
					dataspace_in_file = H5Dget_space(dataset);
					datatype =  H5Dget_type(dataset);
					dims[0] = 1;
					dims[1] = 1; //hdf5_rank = 1 [if dims[1] = 1: 1; else: 2]
					hdf5_rank = 1;
					start[0] = N_redshiftcone;
					start[1] = 0;
					count[0] = 1;
					count[1] = 1;
					dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
					bufscalar[0] = M[i];
					H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
					check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, bufscalar), filename);
					H5Dclose(dataset);
					H5Sclose(dataspace_memory);
					H5Sclose(dataspace_in_file);
					H5Tclose(datatype);

					//writing out the i-th particle's comoving distance from the center
					dataset = H5Dopen2(redshiftcone, "/PartType1/ComovingDistances", H5P_DEFAULT);
					dataspace_in_file = H5Dget_space(dataset);
					datatype =  H5Dget_type(dataset);
					dims[0] = 1;
					dims[1] = 1; //hdf5_rank = 1 [if dims[1] = 1: 1; else: 2]
					hdf5_rank = 1;
					start[0] = N_redshiftcone;
					start[1] = 0;
					count[0] = 1;
					count[1] = 1;
					dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
					bufscalar[0] = COMOVING_DISTANCE;
					H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
					check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, bufscalar), filename);
					H5Dclose(dataset);
					H5Sclose(dataspace_memory);
					H5Sclose(dataspace_in_file);
					H5Tclose(datatype);

					//writing out the i-th particle's redshift
					dataset = H5Dopen2(redshiftcone, "/PartType1/Redshifts", H5P_DEFAULT);
					dataspace_in_file = H5Dget_space(dataset);
					datatype =  H5Dget_type(dataset);
					dims[0] = 1;
					dims[1] = 1; //hdf5_rank = 1 [if dims[1] = 1: 1; else: 2]
					hdf5_rank = 1;
					start[0] = N_redshiftcone;
					start[1] = 0;
					count[0] = 1;
					count[1] = 1;
					dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
					bufscalar[0] = z_write;
					H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
					check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, bufscalar), filename);
					H5Dclose(dataset);
					H5Sclose(dataspace_memory);
					H5Sclose(dataspace_in_file);
					H5Tclose(datatype);

					IN_CONE[i] = true;
					N_redshiftcone++;
					COUNT++;
				}
			}
		}
		headergrp = H5Gopen2(redshiftcone, "/Header", H5P_DEFAULT);
		hid_t valid_attribute = headergrp >= 0 ? H5Aopen(headergrp, "StePS_ValidCount", H5P_DEFAULT) : -1;
		if(valid_attribute < 0 || H5Awrite(valid_attribute, H5T_NATIVE_INT, &N_redshiftcone) < 0)
		{
			fprintf(stderr, "Error: cannot update cone particle count in %s.\n", filename);
			abort();
		}
		H5Aclose(valid_attribute);
		H5Gclose(headergrp);
		if(H5Fclose(redshiftcone) < 0)
		{
			fprintf(stderr, "Error: cannot finish writing redshift cone %s.\n", filename);
			abort();
		}

	}
	#endif
	printf("%i particles were written out.\n", COUNT);
	COUNT = 0;

}

void write_ascii_snapshot(REAL* x, REAL *v)
{
	int i,k;
	char A[20];
	REAL H0_dimless;
	if(H0_INDEPENDENT_UNITS != 0)
	{
		 H0_dimless = H0*UNIT_V/100.0;
	}
	else
	{
		H0_dimless = 1.0;
	}
	if(COSMOLOGY == 1)
	{
		if(OUTPUT_TIME_VARIABLE == 0)
		{
			sprintf(A, "%d", (int)(round(100*t_next*UNIT_T)));
		}
		else
		{
			sprintf(A, "%d", (int)(round(1000*t_next)));
		}
	}
	else
	{
		sprintf(A, "%d", (int)(round(100*t_next)));
	}
	char filename[0x400];
	if(OUTPUT_TIME_VARIABLE == 0)
	{
		int length = snprintf(filename, sizeof(filename), "%st%s.dat", OUT_DIR, A);
		if(length < 0 || length >= (int)sizeof(filename))
		{
			fprintf(stderr, "Error: The output file name truncated.\nAborting.\n");
			abort();
		}
	}
	else
	{
		int length = snprintf(filename, sizeof(filename), "%sz%s.dat", OUT_DIR, A);
		if(length < 0 || length >= (int)sizeof(filename))
		{
			fprintf(stderr, "Error: The output file name truncated.\nAborting.\n");
			abort();
		}
	}
	if(RESTART == 1)
	{
		char base[sizeof(filename)];
		memcpy(base, filename, strlen(filename) + 1);
		base[strlen(base) - 4] = '\0';
		struct stat info;
		unsigned int serial = 0;
		while(lstat(filename, &info) == 0)
		{
			if(serial == UINT_MAX ||
			   snprintf(filename, sizeof(filename), "%s_restart_%u.dat", base, ++serial) >= (int)sizeof(filename))
			{
				fprintf(stderr, "Error: cannot create a unique ASCII snapshot name.\n");
				abort();
			}
		}
		if(errno != ENOENT)
		{
			fprintf(stderr, "Error: cannot check snapshot path %s: %s\n", filename, strerror(errno));
			abort();
		}
	}
	if(COSMOLOGY == 0)
	{
			printf("Saving the  \"%s\" snapshot file... \nt = %.15f", filename, T);
	}
	else
	{
		if(OUTPUT_TIME_VARIABLE == 0)
		{
			printf("Saving the \"%s\" snapshot file... \nt = %.15fGy\nz = %.15f\n", filename, T*UNIT_T, 1.0/a-1.0);
		}
		else
		{
			printf("Saving the \"%s\" snapshot file... \nt = %.15fGy\nz = %.15f\n", filename, T*UNIT_T, 1.0/a-1.0);
		}
	}
	FILE *coordinate_file;
	coordinate_file = fopen(filename, RESTART == 1 ? "wx" : "w");
	if(!coordinate_file)
	{
		fprintf(stderr, "Error: cannot open snapshot %s for writing.\n", filename);
		abort();
	}
	fprintf(coordinate_file, "# StePS snapshot: time_internal=%.17g a=%.17g cone_count=%d particles=%d\n",
	        T, a, snapshot_cone_count(), N);

	for(i=0; i<N; i++)
	{
		for(k=0; k<3; k++)
		{
			fprintf(coordinate_file, "%.16f\t",x[3*i+k]*H0_dimless);
		}
		for(k=0; k<3; k++)
		{
			//writing out zero speeds if glassmaking is on
			#ifdef GLASS_MAKING
			fprintf(coordinate_file, "%.16f\t", 0.0);
			#else
			fprintf(coordinate_file, "%.16f\t",v[3*i+k]*sqrt(a)*UNIT_V); //km/s * sqrt(a) output
			#endif
		}
		fprintf(coordinate_file, "%.16f\t",M[i]*H0_dimless);
		fprintf(coordinate_file, "\n");
	}

	int write_error = ferror(coordinate_file);
	if(fclose(coordinate_file) != 0 || write_error)
	{
		fprintf(stderr, "Error: cannot finish writing snapshot %s.\n", filename);
		abort();
	}
}

void Log_write() //Writing logfile
{
	FILE *LOGFILE;
	char A[] = "Logfile.dat";
	char filename[0x100];
	if(snprintf(filename, sizeof(filename), "%s%s", OUT_DIR, A) < 0)
	{
		fprintf(stderr, "Error: The name of the logfile got truncated.\nAborting.\n");
		abort();
	}
	if(file_exist(filename) == 0)
	{
		LOGFILE = fopen(filename, "a");
		//Writing header
		//Program information
		fprintf(LOGFILE, "# %s logfile\n# code version: %s\n# git commit: %s\n# git branch: %s\n# build date: %s\n", PROGRAMNAME, PROGRAM_VERSION, GIT_COMMIT_ID, GIT_BRANCH, BUILD_DATE);
		//Cosmological parameters
		if(COSMOLOGY == 1)
		{
			fprintf(LOGFILE, "# Cosmological parameters used:\n");
			fprintf(LOGFILE, "# H0 = %.2f km/s/Mpc, Omega_m0 = %.5f, Omega_l0 = %.5f, Omega_r0 = %.5e", H0*UNIT_V, Omega_m, Omega_lambda, Omega_r);
			#if COSMOPARAM==1
			fprintf(LOGFILE, ", w0 = %.5f", w0);
			#elif COSMOPARAM==2
			fprintf(LOGFILE, ", w0 = %.5f, wa = %.5f", w0, wa);
			#elif COSMOPARAM==-1
			fprintf(LOGFILE, "\n Tabulated expansion history from %s", EXPANSION_FILE);
			#endif
			fprintf(LOGFILE, "\n");
		}
		//Topology information
		#if defined(PERIODIC)
			fprintf(LOGFILE, "# Topological manifold: T^3 (Periodic box)\n");
			if (H0_INDEPENDENT_UNITS == 0)
				fprintf(LOGFILE, "# Box size: %.3f Mpc\n", L);
			else
				fprintf(LOGFILE, "# Box size: %.3f Mpc/h\n", L*H0*UNIT_V/100.0);
		#elif defined(PERIODIC_Z)
			fprintf(LOGFILE, "# Topological manifold: S^1xR^2 (Periodic cylinder)\n");
			if (H0_INDEPENDENT_UNITS == 0)
				fprintf(LOGFILE, "# Cylinder height: %.3f Mpc\tCylinder radius: %.3f Mpc\n", L, Rsim);
			else
				fprintf(LOGFILE, "# Cylinder height: %.3f Mpc/h\tCylinder radius: %.3f Mpc/h\n", L*H0*UNIT_V/100.0, Rsim*H0*UNIT_V/100.0);
		#elif defined(POINCARE_DODECAHEDRAL)
			fprintf(LOGFILE, "# Topological manifold: S^3/I* (Poincare Dodecahedral Space)\n");
			if (H0_INDEPENDENT_UNITS == 0)
				fprintf(LOGFILE, "# Curvature radius: %.3f Mpc\tSimulation radius: %.3f Mpc\n", (double)PDS_R_CURV, Rsim);
			else
				fprintf(LOGFILE, "# Curvature radius: %.3f Mpc/h\tSimulation radius: %.3f Mpc/h\n", (double)PDS_R_CURV*H0*UNIT_V/100.0, Rsim*H0*UNIT_V/100.0);
		#else
			fprintf(LOGFILE, "# Topological manifold: R^3 (Euclidean 3-space)\n");
			if (H0_INDEPENDENT_UNITS == 0)
				fprintf(LOGFILE, "# Simulation radius: %.3f Mpc\n", Rsim);
			else
				fprintf(LOGFILE, "# Simulation radius: %.3f Mpc/h\n", Rsim*H0*UNIT_V/100.0);
		#endif
		//Writing column headers
		fprintf(LOGFILE, "# Time[Gy]\tMax_Error\tStep_Size[Gy]\tScale factor\tRedshift\tHubble_Parameter[km/s/Mpc]\tDeceleration_Parameter\tOmega_m_Effective\n");
		//Writing first line
		fprintf(LOGFILE, "%.15f\t%e\t%e\t%.15f\t%.15f\t%.15f\t%.15f\t%.10f\n", T*UNIT_T, errmax, h*UNIT_T, a, 1.0/a-1.0, Hubble_param*UNIT_V, Decel_param, Omega_m_eff);
	}
	else
	{
		LOGFILE = fopen(filename, "a");
		fprintf(LOGFILE, "%.15f\t%e\t%e\t%.15f\t%.15f\t%.15f\t%.15f\t%.10f\n", T*UNIT_T, errmax, h*UNIT_T, a, 1.0/a-1.0, Hubble_param*UNIT_V, Decel_param, Omega_m_eff);
	}
	fclose(LOGFILE);
}
#ifdef GLASS_MAKING
void Log_write_glass(REAL F_mean, REAL Fmax, REAL A_mean, REAL A_max, REAL dmean, REAL dmax, REAL V_mean, REAL V_max)
{
	FILE *LOGFILE;
	char A[] = "Glass_logfile.dat";
	char filename[0x100];
	if(snprintf(filename, sizeof(filename), "%s%s", OUT_DIR, A) < 0)
	{
		fprintf(stderr, "Error: The name of the glass logfile got truncated.\nAborting.\n");
		abort();
	}
	if(file_exist(filename) == 0)
	{
		LOGFILE = fopen(filename, "a");
		//Writing header
		//Program information
		fprintf(LOGFILE, "# %s glass making logfile\n# code version: %s\n# git commit: %s\n# git branch: %s\n# build date: %s\n", PROGRAMNAME, PROGRAM_VERSION, GIT_COMMIT_ID, GIT_BRANCH, BUILD_DATE);
		//Cosmological parameters
		if(COSMOLOGY == 1)
		{
			fprintf(LOGFILE, "# Cosmological parameters used:\n");
			fprintf(LOGFILE, "# H0 = %.2f km/s/Mpc, Omega_m0 = %.5f, Omega_l0 = %.5f, Omega_r0 = %.5e", H0*UNIT_V, Omega_m, Omega_lambda, Omega_r);
			#if COSMOPARAM==1
			fprintf(LOGFILE, ", w0 = %.5f", w0);
			#elif COSMOPARAM==2
			fprintf(LOGFILE, ", w0 = %.5f, wa = %.5f", w0, wa);
			#elif COSMOPARAM==-1
			fprintf(LOGFILE, "\n Tabulated expansion history from %s", EXPANSION_FILE);
			#endif
			fprintf(LOGFILE, "\n");
		}
		//Topology information
		#if defined(PERIODIC)
			fprintf(LOGFILE, "# Topological manifold: T^3 (Periodic box)\n");
			if (H0_INDEPENDENT_UNITS == 0)
				fprintf(LOGFILE, "# Box size: %.3f Mpc\n", L);
			else
				fprintf(LOGFILE, "# Box size: %.3f Mpc/h\n", L*H0*UNIT_V/100.0);
		#elif defined(PERIODIC_Z)
			fprintf(LOGFILE, "# Topological manifold: S^1xR^2 (Periodic cylinder)\n");
			if (H0_INDEPENDENT_UNITS == 0)
				fprintf(LOGFILE, "# Cylinder height: %.3f Mpc\tCylinder radius: %.3f Mpc\n", L, Rsim);
			else
				fprintf(LOGFILE, "# Cylinder height: %.3f Mpc/h\tCylinder radius: %.3f Mpc/h\n", L*H0*UNIT_V/100.0, Rsim*H0*UNIT_V/100.0);
		#elif defined(POINCARE_DODECAHEDRAL)
			fprintf(LOGFILE, "# Topological manifold: S^3/I* (Poincare Dodecahedral Space)\n");
			if (H0_INDEPENDENT_UNITS == 0)
				fprintf(LOGFILE, "# Curvature radius: %.3f Mpc\tSimulation radius: %.3f Mpc\n", (double)PDS_R_CURV, Rsim);
			else
				fprintf(LOGFILE, "# Curvature radius: %.3f Mpc/h\tSimulation radius: %.3f Mpc/h\n", (double)PDS_R_CURV*H0*UNIT_V/100.0, Rsim*H0*UNIT_V/100.0);
		#else
			fprintf(LOGFILE, "# Topological manifold: R^3 (Euclidean 3-space)\n");
			if (H0_INDEPENDENT_UNITS == 0)
				fprintf(LOGFILE, "# Simulation radius: %.3f Mpc\n", Rsim);
			else
				fprintf(LOGFILE, "# Simulation radius: %.3f Mpc/h\n", Rsim*H0*UNIT_V/100.0);
		#endif
		//Writing column headers
		fprintf(LOGFILE, "# 1. Cosmic time[Gy]\t2. Scale factor (a/a_start)\t3. Redshift\t4. Hubble_Parameter[km/s/Mpc]\t5. Deceleration_Parameter\t6. Mean(F)\t7. Max(F)\t8. Mean(A)\t9. Max(A)\t10. Mean(disp)\t11. Max(disp)\t12. Mean(velocity)[km/s]\t13. Max(velocity)[km/s]\n");
		//Writing first line
		fprintf(LOGFILE, "%.15f\t%e\t%e\t%.15f\t%.15f\t%.15f\t%.15f\t%.15f\t%.15f\t%.15f\t%.15f\t%.15f\t%.15f\n", T*UNIT_T, a/a_start, 1.0/a-1.0, Hubble_param*UNIT_V, Decel_param, F_mean, Fmax, A_mean, A_max, dmean, dmax, V_mean*UNIT_V, V_max*UNIT_V);
	}
	else
	{
		LOGFILE = fopen(filename, "a");
		fprintf(LOGFILE, "%.15f\t%e\t%e\t%.15f\t%.15f\t%.15f\t%.15f\t%.15f\t%.15f\t%.15f\t%.15f\t%.15f\t%.15f\n", T*UNIT_T, a/a_start, 1.0/a-1.0, Hubble_param*UNIT_V, Decel_param, F_mean, Fmax, A_mean, A_max, dmean, dmax, V_mean*UNIT_V, V_max*UNIT_V);
	}
	fclose(LOGFILE);
}
#endif

void save_function_to_ascii_table(char *filename, REAL x_min, REAL x_max, REAL deltax, REAL *values, int Ntable, char* header)
{
	//Saving a function to an ascii table
	// Input parameters:
	// filename: the name of the output ascii file
	// x_min: the minimum x value
	// x_max: the maximum x value
	// deltax: the step size in x
	// values: array containing the function values
	// Ntable: number of entries in the values array
	// header: header string to be written at the top of the file

	FILE *output_file;
	output_file = fopen(filename, "w");
	fprintf(output_file, "%s\n", header);
	REAL argument = x_min;
	for(int i=0; i<Ntable; i++)
	{
		if(argument > x_max) break;
		fprintf(output_file, "%.6f\t%.15f\n", argument, values[i]);
		argument += deltax;
	}
	fclose(output_file);
}

#ifdef HAVE_HDF5

void read_hdf5_ic(char *ic_file, bool allocate_memory)
{
	//Reading initial conditions from an HDF5 file
	// Input parameters:
	// ic_file: the name of the HDF5 file containing the initial conditions
	// allocate_memory: if true, memory will be allocated for the particle data arrays. if false, the function will assume that the memory is already allocated.
	hid_t attr_id = 0;
	hid_t group = 0;
	hid_t dataset = 0;
	hid_t datatype = 0;
	hid_t dataspace_in_file = 0;
	hid_t IC = 0;
	int Nbuf[6];
	printf("Reading the %s IC file...\n", ic_file);
	fflush(stdout);
	IC = H5Fopen(ic_file, H5F_ACC_RDONLY, H5P_DEFAULT);
	//reading the total number of particles from the header
	group = H5Gopen2(IC,"Header", H5P_DEFAULT);
	attr_id = H5Aopen(group, "NumPart_ThisFile", H5P_DEFAULT);
	H5Aread(attr_id,  H5T_NATIVE_INT, Nbuf);
	N = Nbuf[1];
	printf("\tThe number of particles:\t%i\n", N);
	fflush(stdout);
	H5Aclose(attr_id);
	H5Gclose(group);
	if(allocate_memory)
	{
		//Allocating memory
		printf("\tAllocating memory for the particle data arrays...\n");
		//Allocating memory for the coordinates
		if(!(x = (REAL*)malloc(3*N*sizeof(REAL))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for x.\n", rank);
			fflush(stderr);
			exit(-2);
		}
		//Allocating memory for the velocities
		if(!(v = (REAL*)malloc(3*N*sizeof(REAL))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for v.\n", rank);
			fflush(stderr);
			exit(-2);
		}
		//Allocating memory for the forces
		if(!(F = (REAL*)malloc(3*N*sizeof(REAL))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for F.\n", rank);
			fflush(stderr);
			exit(-2);
		}
		//Allocating memory for the masses
		if(!(M = (REAL*)malloc(N*sizeof(REAL))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for M.\n", rank);
			fflush(stderr);
			exit(-2);
		}
		//Allocating memory for the softening lengths
		if(!(SOFT_LENGTH = (REAL*)malloc(N*sizeof(REAL))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for SOFT_LENGTH.\n", rank);
			fflush(stderr);
			exit(-2);
		}
	}
	//reading the particle coordinates
	printf("\tReading /PartType1/Coordinates\n");
	fflush(stdout);
	dataset = H5Dopen2(IC, "/PartType1/Coordinates", H5P_DEFAULT);
    dataspace_in_file = H5Dget_space(dataset);
	datatype =  H5Dget_type(dataset);
#ifdef USE_SINGLE_PRECISION
	if(H5Tequal(datatype, H5T_NATIVE_FLOAT))
	{
		check_hdf5_read(H5Dread(dataset, datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, x), ic_file);
	}
	else
	{
		printf("\t\tData stored in doubles.\n");
		double* buffer;
		if(!(buffer = (double*)malloc(3*N*sizeof(double))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for x_buffer.\n", rank);
			exit(-2);
		}
		check_hdf5_read(H5Dread(dataset, datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer), ic_file);
		for (int i = 0; i < 3*N; i++)
		{
			x[i] = (REAL) buffer[i];
		}
		free(buffer);
	}
#else
	if(H5Tequal(datatype, H5T_NATIVE_DOUBLE))
	{
		check_hdf5_read(H5Dread(dataset, datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, x), ic_file);
	}
	else
	{
		printf("\t\tData stored in floats.\n");
		float* buffer;
		if(!(buffer = (float*)malloc(3*N*sizeof(float))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for x_buffer.\n", rank);
			exit(-2);
		}
		check_hdf5_read(H5Dread(dataset, datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer), ic_file);
		for (int i = 0; i < 3*N; i++)
		{
			x[i] = (REAL) buffer[i];
		}
		free(buffer);
	}
#endif
	H5Tclose(datatype);
	H5Sclose(dataspace_in_file);
	H5Dclose(dataset);
	//reading the particle velocities
	printf("\tReading /PartType1/Velocities\n");
	fflush(stdout);
	dataset = H5Dopen2(IC, "/PartType1/Velocities", H5P_DEFAULT);
	dataspace_in_file = H5Dget_space(dataset);
	datatype =  H5Dget_type(dataset);
#ifdef USE_SINGLE_PRECISION
	if(H5Tequal(datatype, H5T_NATIVE_FLOAT))
	{
		check_hdf5_read(H5Dread(dataset, datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, v), ic_file);
	}
	else
	{
		printf("\t\tData stored in doubles.\n");
		double* buffer;
		if(!(buffer = (double*)malloc(3*N*sizeof(double))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for v_buffer.\n", rank);
			exit(-2);
		}
		check_hdf5_read(H5Dread(dataset, datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer), ic_file);
		for (int i = 0; i < 3*N; i++)
		{
			v[i] = (REAL) buffer[i];
		}
		free(buffer);
	}
#else
	if(H5Tequal(datatype, H5T_NATIVE_DOUBLE))
	{
		check_hdf5_read(H5Dread(dataset, datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, v), ic_file);
	}
	else
	{
		printf("\t\tData stored in floats.\n");
		float* buffer;
		if(!(buffer = (float*)malloc(3*N*sizeof(float))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for v_buffer.\n", rank);
			exit(-2);
		}
		check_hdf5_read(H5Dread(dataset, datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer), ic_file);
		for (int i = 0; i < 3*N; i++)
		{
			v[i] = (REAL) buffer[i];
		}
		free(buffer);
		}
#endif
	H5Tclose(datatype);
	H5Sclose(dataspace_in_file);
	H5Dclose(dataset);
	//reading the particle masses
	// checking if the masses are stored in the file
	if (H5Lexists(IC, "/PartType1/Masses", H5P_DEFAULT) <= 0)
	{
		printf("\tMasses not found in the IC file. Assuming constant mass resolution in the full simulation volume.\n");
		// the mass resolution is stored in the header as the second value in the attribute: "/Header/MassTable"
		group = H5Gopen2(IC,"Header", H5P_DEFAULT);
		attr_id = H5Aopen(group, "MassTable", H5P_DEFAULT);
		REAL mass_table[6];
		datatype =  H5Aget_type(attr_id);
#ifdef USE_SINGLE_PRECISION
		if(H5Tequal(datatype, H5T_NATIVE_FLOAT))
		{
			H5Aread(attr_id,  H5T_NATIVE_FLOAT, &mass_table);
		}
		else
		{
			printf("\t\tData stored in doubles.\n");
			double* buffer;
			if(!(buffer = (double*)malloc(6*sizeof(double))))
			{
				fprintf(stderr, "MPI task %i: failed to allocate memory for mass_table_buffer.\n", rank);
				exit(-2);
			}
			H5Aread(attr_id,  H5T_NATIVE_DOUBLE, buffer);
			for (int i = 0; i < 6; i++)
			{
				mass_table[i] = (REAL) buffer[i];
			}
			free(buffer);
		}
#else
		if(H5Tequal(datatype, H5T_NATIVE_DOUBLE))
		{
			H5Aread(attr_id,  H5T_NATIVE_DOUBLE, &mass_table);
		}
		else
		{
			printf("\t\tData stored in floats.\n");
			float* buffer;
			if(!(buffer = (float*)malloc(6*sizeof(float))))
			{
				fprintf(stderr, "MPI task %i: failed to allocate memory for mass_table_buffer.\n", rank);
				exit(-2);
			}
			H5Aread(attr_id,  H5T_NATIVE_FLOAT, buffer);
			for (int i = 0; i < 6; i++)
			{
				mass_table[i] = (REAL) buffer[i];
			}
			free(buffer);
		}
#endif
		H5Aclose(attr_id);
		H5Gclose(group);
		// mass_table[0] is the mass of the first particle type (gas), mass_table[1] is the mass of the second particle type (dark matter)
		printf("\tThe particle mass is set to %.7f * 10^10 Msol(/h)\n", mass_table[1]);
		// set the mass of all particles to the mass of the second particle type (dark matter)
		for(int i = 0; i < N; i++)
		{
			M[i] = mass_table[1]/10.0;
		}
		H5Fclose(IC);
		printf("...done\n\n");
		fflush(stdout);
		return;
	}

	printf("\tReading /PartType1/Masses\n");
	dataset = H5Dopen2(IC, "/PartType1/Masses", H5P_DEFAULT);
	dataspace_in_file = H5Dget_space(dataset);
	datatype =  H5Dget_type(dataset);
#ifdef USE_SINGLE_PRECISION
	if(H5Tequal(datatype, H5T_NATIVE_FLOAT))
	{
		check_hdf5_read(H5Dread(dataset, datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, M), ic_file);
	}
	else
	{
		printf("\t\tData stored in doubles.\n");
		double* buffer;
		if(!(buffer = (double*)malloc(N*sizeof(double))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for M_buffer.\n", rank);
			exit(-2);
		}
		check_hdf5_read(H5Dread(dataset, datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer), ic_file);
		for (int i = 0; i < N; i++)
		{
			M[i] = (REAL) buffer[i];
		}
		free(buffer);
	}
#else
	if(H5Tequal(datatype, H5T_NATIVE_DOUBLE))
	{
		check_hdf5_read(H5Dread(dataset, datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, M), ic_file);
	}
	else
	{
		printf("\t\tData stored in floats.\n");
		float* buffer;
		if(!(buffer = (float*)malloc(N*sizeof(float))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for M_buffer.\n", rank);
			exit(-2);
		}
		check_hdf5_read(H5Dread(dataset, datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer), ic_file);
		for (int i = 0; i < N; i++)
		{
			M[i] = (REAL) buffer[i];
		}
		free(buffer);
	}
#endif
	H5Tclose(datatype);
	H5Sclose(dataspace_in_file);
	H5Dclose(dataset);

#ifdef POINCARE_DODECAHEDRAL
	// Allocate 4D quaternion position array
	if(allocate_memory)
	{
		if(!(PDS_Q = (REAL*)malloc(4*N*sizeof(REAL))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for PDS_Q.\n", rank);
			exit(-2);
		}
		#ifdef PDS_INTRINSIC
		//Tangent velocity state, allocated alongside PDS_Q.  Integration is serial on
		//rank 0 and the force kernels never read U, so it is not MPI-broadcast.
		if(!(PDS_U = (REAL*)malloc(4*N*sizeof(REAL))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for PDS_U.\n", rank);
			exit(-2);
		}
		#endif
	}
	// Load precomputed quaternions if present, otherwise convert from Cartesian
	if(H5Lexists(IC, "/PartType1/Quaternions", H5P_DEFAULT) > 0)
	{
		printf("\tReading /PartType1/Quaternions\n");
		fflush(stdout);
		dataset = H5Dopen2(IC, "/PartType1/Quaternions", H5P_DEFAULT);
		dataspace_in_file = H5Dget_space(dataset);
		datatype = H5Dget_type(dataset);
#ifdef USE_SINGLE_PRECISION
		if(H5Tequal(datatype, H5T_NATIVE_FLOAT))
		{
			check_hdf5_read(H5Dread(dataset, datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, PDS_Q), ic_file);
		}
		else
		{
			printf("\t\tData stored in doubles.\n");
			double *qbuffer;
			if(!(qbuffer = (double*)malloc(4*N*sizeof(double))))
			{
				fprintf(stderr, "MPI task %i: failed to allocate PDS_Q buffer.\n", rank);
				exit(-2);
			}
			check_hdf5_read(H5Dread(dataset, datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, qbuffer), ic_file);
			for(int i = 0; i < 4*N; i++) PDS_Q[i] = (REAL)qbuffer[i];
			free(qbuffer);
		}
#else
		if(H5Tequal(datatype, H5T_NATIVE_DOUBLE))
		{
			check_hdf5_read(H5Dread(dataset, datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, PDS_Q), ic_file);
		}
		else
		{
			printf("\t\tData stored in floats.\n");
			float *qbuffer;
			if(!(qbuffer = (float*)malloc(4*N*sizeof(float))))
			{
				fprintf(stderr, "MPI task %i: failed to allocate PDS_Q buffer.\n", rank);
				exit(-2);
			}
			check_hdf5_read(H5Dread(dataset, datatype, H5S_ALL, H5S_ALL, H5P_DEFAULT, qbuffer), ic_file);
			for(int i = 0; i < 4*N; i++) PDS_Q[i] = (REAL)qbuffer[i];
			free(qbuffer);
		}
#endif
		H5Tclose(datatype);
		H5Sclose(dataspace_in_file);
		H5Dclose(dataset);
		// The IC's own quaternions are authoritative: pds_wrap_ic() must wrap THESE
		// rather than silently rebuilding q from the (float-rounded) Cartesian x[].
		PDS_Q_FROM_IC = 1;
	}
	else
	{
		// Inverse stereographic projection: q = (R²-r², 2Rx, 2Ry, 2Rz) / (R²+r²)
		printf("\tConverting Cartesian IC to S^3 unit quaternions (inverse stereographic projection)...\n");
		fflush(stdout);
		double R = (double)PDS_R_CURV;
		double R2 = R * R;
		for(int i = 0; i < N; i++)
		{
			double cx = (double)x[3*i];
			double cy = (double)x[3*i+1];
			double cz = (double)x[3*i+2];
			double r2 = cx*cx + cy*cy + cz*cz;
			double denom = R2 + r2;
			PDS_Q[4*i]   = (REAL)((R2 - r2) / denom);
			PDS_Q[4*i+1] = (REAL)(2.0 * R * cx / denom);
			PDS_Q[4*i+2] = (REAL)(2.0 * R * cy / denom);
			PDS_Q[4*i+3] = (REAL)(2.0 * R * cz / denom);
		}
		printf("\t\t...done.\n");
		fflush(stdout);
	}
#endif

	H5Fclose(IC);
	printf("...done\n\n");
	fflush(stdout);
	return;
}

void write_hdf5_snapshot(REAL* x, REAL *v, REAL *M, bool save_accelerations, REAL *F, bool IC_file)
{
	int i, hdf5_rank;
	char buf[500];
	//setting up the output filename
	char filename[0x400];
	if(IC_file)
	{
		int length = snprintf(filename, sizeof(filename), "%sinitial_conditions_%04d.hdf5", OUT_DIR, N_saved_ics);
		if(length < 0 || length >= (int)sizeof(filename))
		{
			fprintf(stderr, "Error: The output file name truncated.\nAborting.\n");
			abort();
		}
		printf("Saving the \"%s\" initial conditions file...\nt=%.14f", filename, T);
	}
	else
	{
		int length = snprintf(filename, sizeof(filename), "%ssnapshot_%04u.hdf5", OUT_DIR, N_snapshot);
		if(length < 0 || length >= (int)sizeof(filename))
		{
			fprintf(stderr, "Error: The output file name truncated.\nAborting.\n");
			abort();
		}
		if(COSMOLOGY == 0)
		{
			printf("Saving the \"%s\" snapshot file...\nt=%.14f", filename, T);
		}
		else
		{
			printf("Saving: the \"%s\" snapshot file...\nt = %.15fGy\na = %.15f\n", filename, T*UNIT_T, a);
		}
	}
	//Output filename set. Creating the output file
	hid_t snapshot = 0;
	hid_t hdf5_grp[6]; //group for the data types (only DM are used in this version)
	hid_t headergrp = 0;
	hid_t dataspace_in_file = 0;
	hid_t dataset = 0;
	hid_t datatype = 0;
	hid_t dataspace_memory;
	hsize_t dims[2], count[2], start[2];
	snapshot = H5Fcreate(filename, RESTART == 1 && !IC_file ? H5F_ACC_EXCL : H5F_ACC_TRUNC,
	                     H5P_DEFAULT, H5P_DEFAULT);
	if(snapshot < 0)
	{
		fprintf(stderr, "Error: cannot create snapshot %s.\n", filename);
		abort();
	}
	//Output file created. Creating the header group, and write the header into the file
	headergrp = H5Gcreate(snapshot, "/Header", 0, H5P_DEFAULT,H5P_DEFAULT);
	//This code only uses DM particles, so type=1 (we do this for gadget compatibility)
	int type = 1;
	sprintf(buf, "/PartType%d", type);
	hdf5_grp[type] = H5Gcreate(snapshot, buf, 0, H5P_DEFAULT,H5P_DEFAULT);
	write_header_attributes_in_hdf5(headergrp);
	if(!IC_file)
	{
		hid_t scalar = H5Screate(H5S_SCALAR);
		hid_t attribute = H5Acreate2(headergrp, "StePS_TimeInternal", H5T_NATIVE_DOUBLE,
		                             scalar, H5P_DEFAULT, H5P_DEFAULT);
		if(scalar < 0 || attribute < 0 || H5Awrite(attribute, H5T_NATIVE_DOUBLE, &T) < 0)
		{
			fprintf(stderr, "Error: cannot write restart time to %s.\n", filename);
			abort();
		}
		H5Aclose(attribute);
		int cone_count = snapshot_cone_count();
		attribute = H5Acreate2(headergrp, "StePS_ConeCount", H5T_NATIVE_INT,
		                       scalar, H5P_DEFAULT, H5P_DEFAULT);
		if(attribute < 0 || H5Awrite(attribute, H5T_NATIVE_INT, &cone_count) < 0)
		{
			fprintf(stderr, "Error: cannot write restart cone count to %s.\n", filename);
			abort();
		}
		H5Aclose(attribute);
		H5Sclose(scalar);
	}
	//header written.

	//Writing out the particle positions
	dims[0] = N;
	dims[1] = 3; //hdf5_rank = 2 [if dims[1] = 1: 1; else: 2]
	hdf5_rank = 2;
	#ifdef USE_SINGLE_PRECISION
		datatype = H5Tcopy(H5T_NATIVE_FLOAT); //coordinates saved as float
	#else
		datatype = H5Tcopy(H5T_NATIVE_DOUBLE); //coordinates saved as double
	#endif
	strcpy(buf, "Coordinates");
	dataspace_in_file = H5Screate_simple(hdf5_rank, dims, NULL);
	dataset = H5Dcreate(hdf5_grp[type], buf, datatype, dataspace_in_file, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
	start[0] = 0;
	start[1] = 0;
	count[0] = N;
	count[1] = 3;
	H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
	dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
	if(H0_INDEPENDENT_UNITS != 0 && COSMOLOGY == 1)
	{
		REAL H0_dimless = H0*UNIT_V/100.0;
		for(i=0;i<3*N;i++)
			x[i] *= H0_dimless;
		check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, x), filename);
		for(i=0;i<3*N;i++)
			x[i] /= H0_dimless;
	}
	else
	{
		check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, x), filename);
	}
	H5Sclose(dataspace_memory);
	H5Dclose(dataset);
	H5Sclose(dataspace_in_file);
	H5Tclose(datatype);

	//Writing out particle velocities
	dims[0] = N;
	dims[1] = 3; //hdf5_rank = 2 [if dims[1] = 1: 1; else: 2]
	hdf5_rank = 2;
	#ifdef USE_SINGLE_PRECISION
		datatype = H5Tcopy(H5T_NATIVE_FLOAT); //velocities saved as float
	#else
		datatype = H5Tcopy(H5T_NATIVE_DOUBLE); //velocities saved as double
	#endif
	strcpy(buf, "Velocities");
	dataspace_in_file = H5Screate_simple(hdf5_rank, dims, NULL);
	dataset = H5Dcreate(hdf5_grp[type], buf, datatype, dataspace_in_file, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
	start[0] = 0;
	start[1] = 0;
	count[0] = N;
	count[1] = 3;
	H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
	dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
	REAL *Velocity_buf;
	if(!(Velocity_buf = (REAL *)malloc(3*N*sizeof(REAL))))
	{
		fprintf(stderr, "MPI task %i: failed to allocate memory for Velocity_buff.\n", rank);
		exit(-2);
	}
	for(i=0;i<3*N;i++)
			Velocity_buf[i] = v[i]*(REAL)sqrt(a)*(REAL)UNIT_V; //km/s * sqrt(a) output
	check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, Velocity_buf), filename);
	H5Sclose(dataspace_memory);
	H5Dclose(dataset);
	H5Sclose(dataspace_in_file);
	H5Tclose(datatype);

	//Writing out particle IDs
	dims[0] = N;
	dims[1] = 1; //hdf5_rank = 2 [if dims[1] = 1: 1; else: 2]
	hdf5_rank = 1;
	datatype = H5Tcopy(H5T_NATIVE_UINT64); //IDs are saved as unsigned 64 bit ints
	strcpy(buf, "ParticleIDs");
	dataspace_in_file = H5Screate_simple(hdf5_rank, dims, NULL);
	dataset = H5Dcreate(hdf5_grp[type], buf, datatype, dataspace_in_file, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
	start[0] = 0;
	start[1] = 0;
	count[0] = N;
	count[1] = 1;
	H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
	dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
	unsigned long long int *ID;
	if(!(ID = (unsigned long long int *)malloc(N*sizeof(unsigned long long int))))
	{
		fprintf(stderr, "MPI task %i: failed to allocate memory for ID.\n", rank);
		exit(-2);
	}
	for(i=0;i<N;i++)
		ID[i] = i;
	check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, ID), filename);
	H5Sclose(dataspace_memory);
	H5Dclose(dataset);
	H5Sclose(dataspace_in_file);
	H5Tclose(datatype);

	//Writing out particle Masses
        dims[0] = N;
        dims[1] = 1; //hdf5_rank = 2 [if dims[1] = 1: 1; else: 2]
        hdf5_rank = 1;
	#ifdef USE_SINGLE_PRECISION
		datatype = H5Tcopy(H5T_NATIVE_FLOAT); //Masses saved as float
	#else
		datatype = H5Tcopy(H5T_NATIVE_DOUBLE); //Masses saved as double
	#endif
  strcpy(buf, "Masses");
  dataspace_in_file = H5Screate_simple(hdf5_rank, dims, NULL);
  dataset = H5Dcreate(hdf5_grp[type], buf, datatype, dataspace_in_file, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  start[0] = 0;
  start[1] = 0;
  count[0] = N;
  count[1] = 1;
  H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
  dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
	if(H0_INDEPENDENT_UNITS != 0 && COSMOLOGY == 1)
	{
		REAL H0_dimless = H0*UNIT_V/100.0;
		for(i=0;i<N;i++)
			M[i] *= H0_dimless;
		check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, M), filename);
		for(i=0;i<N;i++)
			M[i] /= H0_dimless;
	}
	else
	{
		check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, M), filename);
	}
  H5Sclose(dataspace_memory);
  H5Dclose(dataset);
  H5Sclose(dataspace_in_file);
  H5Tclose(datatype);

  //Writing out particle accelerations (if save_accelerations is true)
  if(save_accelerations)
  {
		dims[0] = N;
		dims[1] = 3; //hdf5_rank = 2 [if dims[1] = 1: 1; else: 2]
		hdf5_rank = 2;
		#ifdef USE_SINGLE_PRECISION
			datatype = H5Tcopy(H5T_NATIVE_FLOAT); //velocities saved as float
		#else
			datatype = H5Tcopy(H5T_NATIVE_DOUBLE); //velocities saved as double
		#endif
		strcpy(buf, "Accelerations");
		dataspace_in_file = H5Screate_simple(hdf5_rank, dims, NULL);
		dataset = H5Dcreate(hdf5_grp[type], buf, datatype, dataspace_in_file, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
		start[0] = 0;
		start[1] = 0;
		count[0] = N;
		count[1] = 3;
		H5Sselect_hyperslab(dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);
		dataspace_memory = H5Screate_simple(hdf5_rank, dims, NULL);
		REAL *Acceleration_buf;
		if(!(Acceleration_buf = (REAL *)malloc(3*N*sizeof(REAL))))
		{
			fprintf(stderr, "MPI task %i: failed to allocate memory for Acceleration_buff.\n", rank);
			exit(-2);
		}
		for(i=0;i<3*N;i++)
				Acceleration_buf[i] = F[i]; //in internal code units, output in the same units
		check_hdf5_write(H5Dwrite(dataset, datatype, dataspace_memory, dataspace_in_file, H5P_DEFAULT, Acceleration_buf), filename);
		H5Sclose(dataspace_memory);
		H5Dclose(dataset);
		H5Sclose(dataspace_in_file);
		H5Tclose(datatype);
  }

	H5Gclose(hdf5_grp[1]);
	H5Gclose(headergrp);
	if(H5Fclose(snapshot) < 0)
	{
		fprintf(stderr, "Error: cannot finish writing snapshot %s.\n", filename);
		abort();
	}
	if(IC_file)
	{
		N_saved_ics++;
	}
	else
	{
		N_snapshot++;
	}

}

void write_header_attributes_in_hdf5(hid_t handle)
{
	int i;
	double doublebuf;
	hsize_t adim[1] = { 6 };
	hid_t hdf5_dataspace, hdf5_attribute;

	//NumPart_ThisFile
	hdf5_dataspace = H5Screate(H5S_SIMPLE);
	H5Sset_extent_simple(hdf5_dataspace, 1, adim, NULL);
	hdf5_attribute = H5Acreate(handle, "NumPart_ThisFile", H5T_NATIVE_INT, hdf5_dataspace, H5P_DEFAULT,  H5P_DEFAULT);
	int npart[6];
	for(i=0; i<6; i++)
		npart[i] = 0;
	npart[1] = (int) N;
	H5Awrite(hdf5_attribute, H5T_NATIVE_UINT, npart);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	//NumPart_Total
	hdf5_dataspace = H5Screate(H5S_SIMPLE);
	H5Sset_extent_simple(hdf5_dataspace, 1, adim, NULL);
	hdf5_attribute = H5Acreate(handle, "NumPart_Total", H5T_NATIVE_UINT, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, H5T_NATIVE_UINT, npart);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	//NumPart_Total_HighWord
	hdf5_dataspace = H5Screate(H5S_SIMPLE);
	H5Sset_extent_simple(hdf5_dataspace, 1, adim, NULL);
	for(i=0; i<6; i++)
		npart[i] = 0;
	hdf5_attribute = H5Acreate(handle, "NumPart_Total_HighWord", H5T_NATIVE_UINT, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, H5T_NATIVE_UINT, npart);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	//MassTable
	hdf5_dataspace = H5Screate(H5S_SIMPLE);
	H5Sset_extent_simple(hdf5_dataspace, 1, adim, NULL);
	double mass[6];
	for(i=0; i<6; i++)
		mass[i] = 0.0;
	//mass[1] = (double) M_min;
	hdf5_attribute = H5Acreate(handle, "MassTable", H5T_NATIVE_DOUBLE, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, H5T_NATIVE_DOUBLE, mass);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	//Time (or scale factor)
	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(handle, "Time", H5T_NATIVE_DOUBLE, hdf5_dataspace, H5P_DEFAULT,  H5P_DEFAULT);
	if(COSMOLOGY == 0 || (OUTPUT_TIME_VARIABLE==0 && COMOVING_INTEGRATION==0))
		doublebuf = T*UNIT_T; //physical time
	else
		doublebuf = a; //scalefactor
	H5Awrite(hdf5_attribute, H5T_NATIVE_DOUBLE, &doublebuf);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	//Redshift
	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(handle, "Redshift", H5T_NATIVE_DOUBLE, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	double redshift=(1.0/a-1.0);
	H5Awrite(hdf5_attribute, H5T_NATIVE_DOUBLE, &redshift);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	//BoxSize
	double L_out;
	#ifdef USE_SINGLE_PRECISION
		L_out = (double)L;
	#else
		L_out = L;
	#endif
	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(handle, "BoxSize", H5T_NATIVE_DOUBLE, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	if(H0_INDEPENDENT_UNITS == 0)
	{
		H5Awrite(hdf5_attribute, H5T_NATIVE_DOUBLE, &L_out); //Linear simulation size
	}
	else
	{
		doublebuf = L_out*H0*UNIT_V/100.0; //Linear simulation size
		H5Awrite(hdf5_attribute, H5T_NATIVE_DOUBLE, &doublebuf); //Linear simulation size in Mpc/h
	}
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	//Simulation radius
	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(handle, "SimulationRadius", H5T_NATIVE_DOUBLE, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	double Rsim_out;
	#ifdef USE_SINGLE_PRECISION
		Rsim_out = (double)Rsim;
	#else
		Rsim_out = Rsim;
	#endif
	if(H0_INDEPENDENT_UNITS == 0)
	{
		H5Awrite(hdf5_attribute, H5T_NATIVE_DOUBLE, &Rsim_out); //Simulation radius
	}
	else
	{
		doublebuf = Rsim_out*H0*UNIT_V/100.0; //Simulation radius
		H5Awrite(hdf5_attribute, H5T_NATIVE_DOUBLE, &doublebuf); //Simulation radius in Mpc/h
	}
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	//NumFilesPerSnapshot
	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(handle, "NumFilesPerSnapshot", H5T_NATIVE_INT, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	int numfiles = 1;
	H5Awrite(hdf5_attribute, H5T_NATIVE_INT, &numfiles);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	//Omega0 (Omega_matter)
	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(handle, "Omega0", H5T_NATIVE_DOUBLE, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, H5T_NATIVE_DOUBLE, &Omega_m);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	//OmegaLambda (Omega_dark_energy)
	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(handle, "OmegaLambda", H5T_NATIVE_DOUBLE, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, H5T_NATIVE_DOUBLE, &Omega_lambda);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	//HubbleParam (H0 in 100km/s/Mpc units)
	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(handle, "HubbleParam", H5T_NATIVE_DOUBLE, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	redshift = H0*UNIT_V/100.0;
	H5Awrite(hdf5_attribute, H5T_NATIVE_DOUBLE, &redshift); //H0 - Hubble constant in 100km/s/Mpc units
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	//Parameters of cosmological models beyond LCDM (if applicable)
	#if COSMOPARAM==1 || COSMOPARAM==2
	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(handle, "DE_w0", H5T_NATIVE_DOUBLE, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, H5T_NATIVE_DOUBLE, &w0);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);
	#endif

	#if COSMOPARAM==2
	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(handle, "DE_wa", H5T_NATIVE_DOUBLE, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, H5T_NATIVE_DOUBLE, &wa);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);
	#endif

	//Flags for Compile time options, program name, and version info
	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hid_t str_type = H5Tcopy(H5T_C_S1);
	H5Tset_size(str_type, strlen(PROGRAMNAME) + 1);
	H5Tset_cset(str_type, H5T_CSET_ASCII);

	// Name of the executable
	hdf5_attribute = H5Acreate(handle, "ProgramName", str_type, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, str_type, (const void*)PROGRAMNAME);
	H5Aclose(hdf5_attribute);

	// Version of the executable
	H5Tset_size(str_type, strlen(PROGRAM_VERSION) + 1);
	hdf5_attribute = H5Acreate(handle, "ProgramVersion", str_type, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, str_type, (const void*)PROGRAM_VERSION);
	H5Aclose(hdf5_attribute);

	// Build date of the executable
	H5Tset_size(str_type, strlen(BUILD_DATE) + 1);
	hdf5_attribute = H5Acreate(handle, "ProgramBuildDate", str_type, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, str_type, (const void*)BUILD_DATE);
	H5Aclose(hdf5_attribute);

	// Compiler version used for the executable
	H5Tset_size(str_type, strlen(COMPILER_VERSION) + 1);
	hdf5_attribute = H5Acreate(handle, "ProgramCompiler", str_type, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, str_type, (const void*)COMPILER_VERSION);
	H5Aclose(hdf5_attribute);

	//Git commit ID of the executable
	H5Tset_size(str_type, strlen(GIT_COMMIT_ID) + 1);
	hdf5_attribute = H5Acreate(handle, "ProgramCommitID", str_type, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, str_type, (const void*)GIT_COMMIT_ID);
	H5Aclose(hdf5_attribute);
	
	//Branch name of the executable
	H5Tset_size(str_type, strlen(GIT_BRANCH) + 1);
	hdf5_attribute = H5Acreate(handle, "ProgramBranchName", str_type, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, str_type, (const void*)GIT_BRANCH);
	H5Aclose(hdf5_attribute);

	//Boundary conditions
	#if defined(PERIODIC)
	//Periodic (3-torus) boundary conditions
	H5Tset_size(str_type, strlen("T^3") + 1);
	hdf5_attribute = H5Acreate(handle, "TopologicalManifold", str_type, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, str_type, (const void*)"T^3");
	H5Aclose(hdf5_attribute);
	#elif defined(PERIODIC_Z)
	//Periodic in z direction, free in x and y (S1xR2 topological manifold)
	H5Tset_size(str_type, strlen("S^1xR^2") + 1);
	hdf5_attribute = H5Acreate(handle, "TopologicalManifold", str_type, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, str_type, (const void*)"S^1xR^2");
	H5Aclose(hdf5_attribute);
	#elif defined(POINCARE_DODECAHEDRAL)
	//Poincare Dodecahedral Space S^3/I* topology
	H5Tset_size(str_type, strlen("S^3/I*") + 1);
	hdf5_attribute = H5Acreate(handle, "TopologicalManifold", str_type, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, str_type, (const void*)"S^3/I*");
	H5Aclose(hdf5_attribute);
	{
		//R_curvature_Mpc: curvature radius of S^3 in Mpc
		hid_t ds_scalar = H5Screate(H5S_SCALAR);
		double r_curv_mpc = (double)PDS_R_CURV;
		if(H0_INDEPENDENT_UNITS != 0)
			r_curv_mpc *= H0*UNIT_V/100.0; //convert to Mpc/h
		hid_t attr_rcurv = H5Acreate(handle, "R_curvature_Mpc", H5T_NATIVE_DOUBLE, ds_scalar, H5P_DEFAULT, H5P_DEFAULT);
		H5Awrite(attr_rcurv, H5T_NATIVE_DOUBLE, &r_curv_mpc);
		H5Aclose(attr_rcurv);
		//Omega_k: curvature density parameter
		hid_t attr_ok = H5Acreate(handle, "Omega_k", H5T_NATIVE_DOUBLE, ds_scalar, H5P_DEFAULT, H5P_DEFAULT);
		H5Awrite(attr_ok, H5T_NATIVE_DOUBLE, &Omega_k);
		H5Aclose(attr_ok);
		//PDS_I_star_order: order of the binary icosahedral group I*
		int pds_order = 120;
		hid_t attr_order = H5Acreate(handle, "PDS_I_star_order", H5T_NATIVE_INT, ds_scalar, H5P_DEFAULT, H5P_DEFAULT);
		H5Awrite(attr_order, H5T_NATIVE_INT, &pds_order);
		H5Aclose(attr_order);
		H5Sclose(ds_scalar);
	}
	#else
	//Free boundary conditions (R^3 topological manifold)
	H5Tset_size(str_type, strlen("R^3") + 1);
	hdf5_attribute = H5Acreate(handle, "TopologicalManifold", str_type, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, str_type, (const void*)"R^3");
	H5Aclose(hdf5_attribute);
	#endif


	H5Sclose(hdf5_dataspace);
	H5Tclose(str_type);

	

	//Flags for GADGET compatibility
	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(handle, "Flag_Sfr", H5T_NATIVE_INT, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	int zero = 0;
	H5Awrite(hdf5_attribute, H5T_NATIVE_INT, &zero);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(handle, "Flag_Cooling", H5T_NATIVE_INT, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, H5T_NATIVE_INT, &zero);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(handle, "Flag_StellarAge", H5T_NATIVE_INT, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, H5T_NATIVE_INT, &zero);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(handle, "Flag_Metals", H5T_NATIVE_INT, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, H5T_NATIVE_INT, &zero);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(handle, "Flag_Feedback", H5T_NATIVE_INT, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, H5T_NATIVE_INT, &zero);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

	hdf5_dataspace = H5Screate(H5S_SIMPLE);
	H5Sset_extent_simple(hdf5_dataspace, 1, adim, NULL);
	hdf5_attribute = H5Acreate(handle, "Flag_Entropy_ICs", H5T_NATIVE_UINT, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, H5T_NATIVE_UINT, &zero);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);
}

#if defined(PERIODIC)
static int read_t3_scalar_attribute(hid_t group, const char *name, hid_t type, void *value)
{
	if (H5Aexists(group, name) <= 0) return -1;
	hid_t attribute = H5Aopen(group, name, H5P_DEFAULT);
	if (attribute < 0) return -1;
	hid_t space = H5Aget_space(attribute);
	int result = -1;
	if (space >= 0 && H5Sget_simple_extent_type(space) == H5S_SCALAR)
		result = H5Aread(attribute, type, value);
	if (space >= 0) H5Sclose(space);
	H5Aclose(attribute);
	return result;
}

//Save the T^3 Ewald force-correction lookup table to HDF5 format
int save_t3_ewald_lookup_table(const char *filename, int Ngrid, REAL boxsize, const REAL *T3_EWALD_FORCE_TABLE)
{
	hid_t datatype = 0;
	hid_t headergrp = 0;
	#ifdef USE_SINGLE_PRECISION
		datatype = H5T_NATIVE_FLOAT; //Force vector components saved as float
	#else
		datatype = H5T_NATIVE_DOUBLE; //Force vector components saved as double
	#endif
    herr_t status;
    hid_t ewald_file = H5Fcreate(filename, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (ewald_file < 0) { fprintf(stderr, "HDF5: cannot create Ewald lookup file %s\n", filename); return -1; }

	//Creating the header group, and write the header into the file
	headergrp = H5Gcreate(ewald_file, "/Header", 0, H5P_DEFAULT,H5P_DEFAULT);
	if (headergrp < 0) { H5Fclose(ewald_file); fprintf(stderr, "HDF5: cannot create header group\n"); return -2; }
    //Creatin the t3_ewald group for storing the dataset
    hid_t g = H5Gcreate2(ewald_file, "/t3_ewald", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (g < 0) { H5Gclose(headergrp); H5Fclose(ewald_file); fprintf(stderr, "HDF5: cannot create ewald group\n"); return -2; }

    // dataset space: (Ngrid, Ngrid, Ngrid, 3)
    hsize_t dims[4] = { (hsize_t)Ngrid, (hsize_t)Ngrid, (hsize_t)Ngrid, (hsize_t)3 };
    hid_t dspace = H5Screate_simple(4, dims, NULL);

    // dataset create
    hid_t dset = H5Dcreate2(g, "T3_EWALD_FORCE_TABLE", datatype, dspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (dset < 0) { H5Sclose(dspace); H5Gclose(g); H5Gclose(headergrp); H5Fclose(ewald_file); fprintf(stderr, "HDF5: cannot create ewald dataset\n"); return -3; }


	// Explicit memory dataspace: same dims as dataset
    hid_t mspace = H5Screate_simple(4, dims, NULL);


    // write raw data
    status = H5Dwrite(dset, datatype, mspace, dspace, H5P_DEFAULT, T3_EWALD_FORCE_TABLE);
    if (status < 0) { fprintf(stderr, "HDF5: dataset write failed\n"); }

	// Writing header attributes
	write_header_attributes_in_hdf5(headergrp);
	//saving the Ewald grid size
	hid_t hdf5_dataspace = H5Screate(H5S_SCALAR);
	hid_t hdf5_attribute = H5Acreate(headergrp, "EWALD_GRID_SIZE", H5T_NATIVE_INT, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	if (hdf5_attribute < 0 || H5Awrite(hdf5_attribute, H5T_NATIVE_INT, &Ngrid) < 0) status = -1;
	if (hdf5_attribute >= 0) H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);
	//saving float/double precision info
	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(headergrp, "EWALD_PRECISION", H5T_NATIVE_INT, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	#ifdef USE_SINGLE_PRECISION
		int precision = 0; //32-bit float
	#else
		int precision = 1; //64-bit double
	#endif
	if (hdf5_attribute < 0 || H5Awrite(hdf5_attribute, H5T_NATIVE_INT, &precision) < 0) status = -1;
	if (hdf5_attribute >= 0) H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);
	const int table_version = 2;
	const double table_boxsize = (double)boxsize;
	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(headergrp, "EWALD_TABLE_VERSION", H5T_NATIVE_INT, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	if (hdf5_attribute < 0 || H5Awrite(hdf5_attribute, H5T_NATIVE_INT, &table_version) < 0) status = -1;
	if (hdf5_attribute >= 0) H5Aclose(hdf5_attribute);
	hdf5_attribute = H5Acreate(headergrp, "EWALD_INTERNAL_BOXSIZE", H5T_NATIVE_DOUBLE, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	if (hdf5_attribute < 0 || H5Awrite(hdf5_attribute, H5T_NATIVE_DOUBLE, &table_boxsize) < 0) status = -1;
	if (hdf5_attribute >= 0) H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

    /* clean-up */
    H5Sclose(mspace);
    H5Dclose(dset);
    H5Sclose(dspace);
	H5Gclose(headergrp);
    H5Gclose(g);
    if (H5Fclose(ewald_file) < 0) status = -1;
    return (status < 0) ? -4 : 0;
}


int load_t3_ewald_lookup_table(const char *filename, int *Ngrid, REAL boxsize, REAL **table_out)
{
	hid_t datatype = 0;
	herr_t status = 0;
	int precision = 0;
	int format_mismatch = 0; //0: no mismatch, 1: file=float/program=double, 2: file=double/program=float
	#ifdef USE_SINGLE_PRECISION
		datatype = H5T_NATIVE_FLOAT; //Force vector components saved as float
		double *mismatchbuf; //temporary buffer for conversion if needed
	#else
		datatype = H5T_NATIVE_DOUBLE; //Force vector components saved as double
		float *mismatchbuf; //temporary buffer for conversion if needed
	#endif

    hid_t f = H5Fopen(filename, H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f < 0)
	{
		fprintf(stderr, "HDF5: cannot open file %s\n", filename);
		return -1;
	}

	//loading the header and reading the Ewald grid size and float/double precision info

	hid_t headergrp = H5Gopen2(f, "/Header", H5P_DEFAULT);
	if (headergrp < 0)
	{
		H5Fclose(f);
		fprintf(stderr, "HDF5: cannot open header group\n");
		return -3;
	}
	int version = 0;
	double stored_boxsize = 0;
	if (read_t3_scalar_attribute(headergrp, "EWALD_TABLE_VERSION", H5T_NATIVE_INT, &version) < 0 ||
	    read_t3_scalar_attribute(headergrp, "EWALD_INTERNAL_BOXSIZE", H5T_NATIVE_DOUBLE, &stored_boxsize) < 0)
	{
		fprintf(stderr, "HDF5: Ewald table lacks current cache metadata\n");
		H5Gclose(headergrp);
		H5Fclose(f);
		return -4;
	}
	if (version != 2 || stored_boxsize != (double)boxsize)
	{
		fprintf(stderr, "HDF5: incompatible Ewald table version or box size\n");
		H5Gclose(headergrp);
		H5Fclose(f);
		return -4;
	}
	int stored_grid = 0;
	status = read_t3_scalar_attribute(headergrp, "EWALD_GRID_SIZE", H5T_NATIVE_INT, &stored_grid);
	if (status < 0)
	{
		H5Gclose(headergrp);
		H5Fclose(f);
		fprintf(stderr, "HDF5: cannot read EWALD_GRID_SIZE attribute\n");
		return -5;
	}
	if (stored_grid != *Ngrid)
	{
		fprintf(stderr, "HDF5: incompatible Ewald grid size (%d, expected %d)\n", stored_grid, *Ngrid);
		H5Gclose(headergrp);
		H5Fclose(f);
		return -4;
	}
	status = read_t3_scalar_attribute(headergrp, "EWALD_PRECISION", H5T_NATIVE_INT, &precision);
	if (status < 0 || (precision != 0 && precision != 1))
	{
		H5Gclose(headergrp);
		H5Fclose(f);
		fprintf(stderr, "HDF5: invalid EWALD_PRECISION attribute\n");
		return -6;
	}
	H5Gclose(headergrp);

	#ifdef USE_SINGLE_PRECISION
		if (precision == 1)
		{
			printf("HDF5 warning: Ewald table precision mismatch (file: double, program: float)\n");
			//Need to read into temporary double buffer and convert to float
			format_mismatch = 2;
		}
	#else
		if (precision == 0)
		{
			printf("HDF5 warning: Ewald table precision mismatch (file: float, program: double)\n");
			//Need to read into temporary float buffer and convert to double
			format_mismatch = 1;
		}
	#endif

    hid_t g = H5Gopen2(f, "/t3_ewald", H5P_DEFAULT);
    if (g < 0)
	{
		H5Fclose(f);
		fprintf(stderr, "HDF5: cannot open group /t3_ewald\n");
		return -2;
	}

    /* Open dataset */
    hid_t dset   = H5Dopen2(g, "T3_EWALD_FORCE_TABLE", H5P_DEFAULT);
    if (dset < 0)
	{
		H5Gclose(g);
		H5Fclose(f);
		fprintf(stderr, "HDF5: cannot open dataset\n");
		return -4;
	}

    hid_t dspace = H5Dget_space(dset);
    int ndims = H5Sget_simple_extent_ndims(dspace);
    if (ndims != 4)
	{
        H5Sclose(dspace);
		H5Dclose(dset);
		H5Gclose(g);
		H5Fclose(f);
        fprintf(stderr, "HDF5: dataset rank != 4\n");
        return -5;
    }
    hsize_t dims[4];
    H5Sget_simple_extent_dims(dspace, dims, NULL);
    if ((int)dims[0] != *Ngrid || (int)dims[1] != *Ngrid || (int)dims[2] != *Ngrid || (int)dims[3] != 3)
	{
        H5Sclose(dspace);
		H5Dclose(dset);
		H5Gclose(g);
		H5Fclose(f);
        fprintf(stderr, "HDF5: dimension mismatch (%llu,%llu,%llu,%llu)\n", (unsigned long long)dims[0], (unsigned long long)dims[1], (unsigned long long)dims[2], (unsigned long long)dims[3]);
        return -6;
    }

    // Create matching memory dataspace (explicitly C order)
    hid_t mspace = H5Screate_simple(4, dims, NULL);

    // Allocate and read
    size_t n = (size_t)(*Ngrid) * (size_t)(*Ngrid) * (size_t)(*Ngrid) * 3u;
    REAL *buf = (REAL*)malloc(n * sizeof(REAL));
    if (!buf)
	{
        H5Sclose(mspace);
		H5Sclose(dspace);
		H5Dclose(dset);
		H5Gclose(g);
		H5Fclose(f);
        fprintf(stderr, "Ewald table malloc failed\n");
        return -7;
    }

	if (format_mismatch == 0)
	{
		//No format mismatch, read directly into output buffer}
		status = H5Dread(dset, datatype, mspace, dspace, H5P_DEFAULT, buf);
		if (status < 0) {
			free(buf);
			H5Sclose(mspace);
			H5Sclose(dspace);
			H5Dclose(dset);
			H5Gclose(g);
			H5Fclose(f);
			fprintf(stderr, "HDF5: dataset read failed\n");
			return -8;
		}
	}
	else if (format_mismatch == 1)
	{
		//File=float, program=double
		#ifndef USE_SINGLE_PRECISION
		size_t n = (size_t)(*Ngrid) * (size_t)(*Ngrid) * (size_t)(*Ngrid) * 3u;
		mismatchbuf = (float*)malloc(n * sizeof(float));
		if (!mismatchbuf)
		{
			free(buf);
			H5Sclose(mspace);
			H5Sclose(dspace);
			H5Dclose(dset);
			H5Gclose(g);
			H5Fclose(f);
			fprintf(stderr, "Ewald table malloc failed\n");
			return -7;
		}
		status = H5Dread(dset, H5T_NATIVE_FLOAT, mspace, dspace, H5P_DEFAULT, mismatchbuf);
		if (status < 0) {
			free(buf);
			free(mismatchbuf);
			H5Sclose(mspace);
			H5Sclose(dspace);
			H5Dclose(dset);
			H5Gclose(g);
			H5Fclose(f);
			fprintf(stderr, "HDF5: dataset read failed\n");
			return -8;
		}
		//Convert to double
		for (size_t i = 0; i < n; i++)
			buf[i] = (REAL)mismatchbuf[i];
		free(mismatchbuf);
		printf("Loaded Ewald lookup table (%i^3) with float->double conversion.\n", *Ngrid);
		#endif
	}
	else if (format_mismatch == 2)
	{
		//File=double, program=float
		#ifdef USE_SINGLE_PRECISION
		size_t n = (size_t)(*Ngrid) * (size_t)(*Ngrid) * (size_t)(*Ngrid) * 3u;
		mismatchbuf = (double*)malloc(n * sizeof(double));
		if (!mismatchbuf)
		{
			free(buf);
			H5Sclose(mspace);
			H5Sclose(dspace);
			H5Dclose(dset);
			H5Gclose(g);
			H5Fclose(f);
			fprintf(stderr, "Ewald table malloc failed\n");
			return -7;
		}
		status = H5Dread(dset, H5T_NATIVE_DOUBLE, mspace, dspace, H5P_DEFAULT, mismatchbuf);
		if (status < 0) {
			free(buf);
			free(mismatchbuf);
			H5Sclose(mspace);
			H5Sclose(dspace);
			H5Dclose(dset);
			H5Gclose(g);
			H5Fclose(f);
			fprintf(stderr, "HDF5: dataset read failed\n");
			return -8;
		}
		//Convert to float
		for (size_t i = 0; i < n; i++)
			buf[i] = (REAL)mismatchbuf[i];
		free(mismatchbuf);
		printf("Loaded Ewald lookup table (%i^3) with double->float conversion.\n", *Ngrid);
		#endif
	}
	else
	{
		//Should not happen
		free(buf);
		H5Sclose(mspace);
		H5Sclose(dspace);
		H5Dclose(dset);
		H5Gclose(g);
		H5Fclose(f);
		fprintf(stderr, "Ewald table format mismatch error\n");
		return -9;
	}

    *table_out = buf;
    H5Sclose(mspace);
    H5Sclose(dspace);
    H5Dclose(dset);
    H5Gclose(g);
    H5Fclose(f);
    return 0;
}

#elif defined(PERIODIC_Z)
//Save the S^1 x R^2 Ewald force-correction lookup table to HDF5 format
int save_s1r2_ewald_lookup_table(const char *filename, int Nrho_grid, int Nz_grid, const REAL *S1R2_EWALD_FORCE_TABLE)
{
	hid_t datatype = 0;
	hid_t headergrp = 0;
	#ifdef USE_SINGLE_PRECISION
		datatype = H5Tcopy(H5T_NATIVE_FLOAT); //Force vector components saved as float
	#else
		datatype = H5Tcopy(H5T_NATIVE_DOUBLE); //Force vector components saved as double
	#endif
    herr_t status;
    hid_t ewald_file = H5Fcreate(filename, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (ewald_file < 0) { fprintf(stderr, "HDF5: cannot create Ewald lookup file %s\n", filename); return -1; }

	//Creating the header group, and write the header into the file
	headergrp = H5Gcreate(ewald_file, "/Header", 0, H5P_DEFAULT,H5P_DEFAULT);
    //Creatin the t3_ewald group for storing the dataset
    hid_t g = H5Gcreate2(ewald_file, "/s1r2_ewald", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (g < 0) { H5Fclose(ewald_file); fprintf(stderr, "HDF5: cannot create ewald group\n"); return -2; }

    // dataset space: (Ngrid, Ngrid, Ngrid, 3)
    hsize_t dims[3] = { (hsize_t)Nrho_grid, (hsize_t)Nz_grid, (hsize_t)2 };
    hid_t dspace = H5Screate_simple(3, dims, NULL);

    // dataset create
    hid_t dset = H5Dcreate2(g, "S1R2_EWALD_FORCE_TABLE", datatype, dspace, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (dset < 0) { H5Sclose(dspace); H5Gclose(g); H5Fclose(ewald_file); fprintf(stderr, "HDF5: cannot create ewald dataset\n"); return -3; }


	// Explicit memory dataspace: same dims as dataset
    hid_t mspace = H5Screate_simple(3, dims, NULL);


    // write raw data
    status = H5Dwrite(dset, datatype, mspace, dspace, H5P_DEFAULT, S1R2_EWALD_FORCE_TABLE);
    if (status < 0) { fprintf(stderr, "HDF5: dataset write failed\n"); }

	// Writing header attributes
	write_header_attributes_in_hdf5(headergrp);
	//saving the Ewald grid size
	hid_t hdf5_dataspace = H5Screate(H5S_SCALAR);
	hid_t hdf5_attribute = H5Acreate(headergrp, "EWALD_GRID_SIZE_RHO", H5T_NATIVE_INT, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, H5T_NATIVE_INT, &Nrho_grid);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);
	//Saving Nz grid size
	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(headergrp, "EWALD_GRID_SIZE_Z", H5T_NATIVE_INT, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	H5Awrite(hdf5_attribute, H5T_NATIVE_INT, &Nz_grid);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);
	//saving float/double precision info
	hdf5_dataspace = H5Screate(H5S_SCALAR);
	hdf5_attribute = H5Acreate(headergrp, "EWALD_PRECISION", H5T_NATIVE_INT, hdf5_dataspace, H5P_DEFAULT, H5P_DEFAULT);
	#ifdef USE_SINGLE_PRECISION
		int precision = 0; //32-bit float
	#else
		int precision = 1; //64-bit double
	#endif
	H5Awrite(hdf5_attribute, H5T_NATIVE_INT, &precision);
	H5Aclose(hdf5_attribute);
	H5Sclose(hdf5_dataspace);

    /* clean-up */
    H5Dclose(dset);
    H5Sclose(dspace);
	H5Gclose(headergrp);
    H5Gclose(g);
    H5Fclose(ewald_file);
    return (status < 0) ? -4 : 0;
}

//Loading the S1xR2 Ewald force-correction lookup table from HDF5 format
int load_s1r2_ewald_lookup_table(const char *filename, int *Nrho_grid, int *Nz_grid, REAL **table_out)
{
	hid_t datatype = 0;
	herr_t status = 0;
	int precision = 0;
	int format_mismatch = 0; //0: no mismatch, 1: file=float/program=double, 2: file=double/program=float
	#ifdef USE_SINGLE_PRECISION
		datatype = H5Tcopy(H5T_NATIVE_FLOAT); //Force vector components saved as float
		double *mismatchbuf; //temporary buffer for conversion if needed
	#else
		datatype = H5Tcopy(H5T_NATIVE_DOUBLE); //Force vector components saved as double
		float *mismatchbuf; //temporary buffer for conversion if needed
	#endif

    hid_t f = H5Fopen(filename, H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f < 0)
	{
		fprintf(stderr, "HDF5: cannot open file %s\n", filename);
		return -1;
	}

	//loading the header and reading the Ewald grid size and float/double precision info

	hid_t headergrp = H5Gopen2(f, "/Header", H5P_DEFAULT);
	if (headergrp < 0)
	{
		H5Fclose(f);
		fprintf(stderr, "HDF5: cannot open header group\n");
		return -3;
	}
	hid_t hdf5_attribute = H5Aopen(headergrp, "EWALD_GRID_SIZE_RHO", H5P_DEFAULT);
	if (hdf5_attribute < 0)
	{
		H5Gclose(headergrp);
		H5Fclose(f);
		fprintf(stderr, "HDF5: cannot open EWALD_GRID_SIZE_RHO attribute\n");
		return -4;
	}
	status = H5Aread(hdf5_attribute, H5T_NATIVE_INT, Nrho_grid);
	if (status < 0)
	{
		H5Aclose(hdf5_attribute);
		H5Gclose(headergrp);
		H5Fclose(f);
		fprintf(stderr, "HDF5: cannot read EWALD_GRID_SIZE_RHO attribute\n");
		return -5;
	}
	H5Aclose(hdf5_attribute);
	hdf5_attribute = H5Aopen(headergrp, "EWALD_GRID_SIZE_Z", H5P_DEFAULT);
	if (hdf5_attribute < 0)
	{
		H5Gclose(headergrp);
		H5Fclose(f);
		fprintf(stderr, "HDF5: cannot open EWALD_GRID_SIZE_Z attribute\n");
		return -4;
	}
	status = H5Aread(hdf5_attribute, H5T_NATIVE_INT, Nz_grid);
	if (status < 0)
	{
		H5Aclose(hdf5_attribute);
		H5Gclose(headergrp);
		H5Fclose(f);
		fprintf(stderr, "HDF5: cannot read EWALD_GRID_SIZE_Z attribute\n");
		return -5;
	}
	H5Aclose(hdf5_attribute);
	hdf5_attribute = H5Aopen(headergrp, "EWALD_PRECISION", H5P_DEFAULT);
	if (hdf5_attribute < 0)
	{
		H5Aclose(hdf5_attribute);
		H5Gclose(headergrp);
		H5Fclose(f);
		fprintf(stderr, "HDF5: cannot open EWALD_PRECISION attribute\n");
		return -6;
	}
	status = H5Aread(hdf5_attribute, H5T_NATIVE_INT, &precision);
	if (status < 0)
	{
		H5Aclose(hdf5_attribute);
		H5Gclose(headergrp);
		H5Fclose(f);
		fprintf(stderr, "HDF5: cannot read EWALD_PRECISION attribute\n");
		return -6;
	}
	H5Aclose(hdf5_attribute);
	H5Gclose(headergrp);

	#ifdef USE_SINGLE_PRECISION
		if (precision == 1)
		{
			printf("HDF5 warning: Ewald table precision mismatch (file: double, program: float)\n");
			//Need to read into temporary double buffer and convert to float
			format_mismatch = 2;
		}
	#else
		if (precision == 0)
		{
			printf("HDF5 warning: Ewald table precision mismatch (file: float, program: double)\n");
			//Need to read into temporary float buffer and convert to double
			format_mismatch = 1;
		}
	#endif

    hid_t g = H5Gopen2(f, "/s1r2_ewald", H5P_DEFAULT);
    if (g < 0)
	{
		H5Fclose(f);
		fprintf(stderr, "HDF5: cannot open group /s1r2_ewald\n");
		return -2;
	}

    /* Open dataset */
    hid_t dset   = H5Dopen2(g, "S1R2_EWALD_FORCE_TABLE", H5P_DEFAULT);
    if (dset < 0)
	{
		H5Gclose(g);
		H5Fclose(f);
		fprintf(stderr, "HDF5: cannot open dataset\n");
		return -4;
	}

    hid_t dspace = H5Dget_space(dset);
    int ndims = H5Sget_simple_extent_ndims(dspace);
    if (ndims != 3)
	{
        H5Sclose(dspace);
		H5Dclose(dset);
		H5Gclose(g);
		H5Fclose(f);
        fprintf(stderr, "HDF5: dataset rank != 3\n");
        return -5;
    }
    hsize_t dims[3];
    H5Sget_simple_extent_dims(dspace, dims, NULL);
    if ((int)dims[0] != *Nrho_grid || (int)dims[1] != *Nz_grid || (int)dims[2] != 2)
	{
        H5Sclose(dspace);
		H5Dclose(dset);
		H5Gclose(g);
		H5Fclose(f);
        fprintf(stderr, "HDF5: dimension mismatch (%llu,%llu,%llu)\n", (unsigned long long)dims[0], (unsigned long long)dims[1], (unsigned long long)dims[2]);
        return -6;
    }

    // Create matching memory dataspace (explicitly C order)
    hid_t mspace = H5Screate_simple(3, dims, NULL);

    // Allocate and read
    size_t n = (size_t)(*Nrho_grid) * (size_t)(*Nz_grid) * 2u;
    REAL *buf = (REAL*)malloc(n * sizeof(REAL));
    if (!buf)
	{
        H5Sclose(mspace);
		H5Sclose(dspace);
		H5Dclose(dset);
		H5Gclose(g);
		H5Fclose(f);
        fprintf(stderr, "Ewald table malloc failed\n");
        return -7;
    }

	if (format_mismatch == 0)
	{
		//No format mismatch, read directly into output buffer}
		status = H5Dread(dset, datatype, mspace, dspace, H5P_DEFAULT, buf);
		if (status < 0) {
			free(buf);
			H5Sclose(mspace);
			H5Sclose(dspace);
			H5Dclose(dset);
			H5Gclose(g);
			H5Fclose(f);
			fprintf(stderr, "HDF5: dataset read failed\n");
			return -8;
		}
	}
	else if (format_mismatch == 1)
	{
		//File=float, program=double
		#ifndef USE_SINGLE_PRECISION
		size_t n = (size_t)(*Nrho_grid) * (size_t)(*Nz_grid) * 2u;
		mismatchbuf = (float*)malloc(n * sizeof(float));
		if (!mismatchbuf)
		{
			H5Fclose(f);
			fprintf(stderr, "Ewald table malloc failed\n");
			return -7;
		}
		status = H5Dread(dset, H5T_NATIVE_FLOAT, mspace, dspace, H5P_DEFAULT, mismatchbuf);
		if (status < 0) {
			free(buf);
			free(mismatchbuf);
			H5Sclose(mspace);
			H5Sclose(dspace);
			H5Dclose(dset);
			H5Gclose(g);
			H5Fclose(f);
			fprintf(stderr, "HDF5: dataset read failed\n");
			return -8;
		}
		//Convert to double
		for (size_t i = 0; i < n; i++)
			buf[i] = (REAL)mismatchbuf[i];
		free(mismatchbuf);
		printf("Loaded Ewald lookup table (%i*%i) with float->double conversion.\n", *Nrho_grid, *Nz_grid);
		#endif
	}
	else if (format_mismatch == 2)
	{
		//File=double, program=float
		#ifdef USE_SINGLE_PRECISION
		size_t n = (size_t)(*Nrho_grid) * (size_t)(*Nz_grid) * 2u;
		mismatchbuf = (double*)malloc(n * sizeof(double));
		if (!mismatchbuf)
		{
			H5Fclose(f);
			fprintf(stderr, "Ewald table malloc failed\n");
			return -7;
		}
		status = H5Dread(dset, H5T_NATIVE_DOUBLE, mspace, dspace, H5P_DEFAULT, mismatchbuf);
		if (status < 0) {
			free(buf);
			free(mismatchbuf);
			H5Sclose(mspace);
			H5Sclose(dspace);
			H5Dclose(dset);
			H5Gclose(g);
			H5Fclose(f);
			fprintf(stderr, "HDF5: dataset read failed\n");
			return -8;
		}
		//Convert to float
		for (size_t i = 0; i < n; i++)
			buf[i] = (REAL)mismatchbuf[i];
		free(mismatchbuf);
		printf("Loaded Ewald lookup table (%i*%i) with double->float conversion.\n", *Nrho_grid, *Nz_grid);
		#endif
	}
	else
	{
		//Should not happen
		free(buf);
		H5Sclose(mspace);
		H5Sclose(dspace);
		H5Dclose(dset);
		H5Gclose(g);
		H5Fclose(f);
		fprintf(stderr, "Ewald table format mismatch error\n");
		return -9;
	}

    *table_out = buf;
    H5Sclose(mspace);
    H5Sclose(dspace);
    H5Dclose(dset);
    H5Gclose(g);
    H5Fclose(f);
    return 0;
}
#elif defined(POINCARE_DODECAHEDRAL)
//The PDS Ewald lookup table I/O (save_pds_ewald_lookup_table /
//load_pds_ewald_lookup_table) has been removed: PDS forces are computed by
//exact 120-image summation with the background-compensated kernel, so no
//lookup table exists any more.  See pds_group.h and forces.cc.
#endif



#endif


int load_IC(char *IC_FILE, int IC_FORMAT)
{
	//Loading initial conditions from a file
	// Input parameters:
	// IC_FILE: the name of the file containing the initial conditions
	// IC_FORMAT: the format of the initial conditions (0 - ASCII, 1-GADGET, 2 - HDF5)
	#ifndef HAVE_HDF5
	if(IC_FORMAT != 0 && IC_FORMAT != 1)
	{
		fprintf(stderr, "Error: bad IC format!\nExiting.\n");
		return (-1);
	}
	#else
	if(IC_FORMAT < 0 || IC_FORMAT > 2)
			{
					fprintf(stderr, "Error: bad IC format!\nExiting.\n");
					return (-1);
			}
	#endif
	if(IC_FORMAT == 0)
	{
		printf("\nThe IC file is in ASCII format.\n");
		fflush(stdout);
		if(file_exist(IC_FILE) == 0)
		{
			fprintf(stderr, "Error: The %s IC file does not exist!\nExiting.\n", IC_FILE);
			return (-1);
		}
		N = measure_N_part_from_ascii_snapshot(IC_FILE);
		FILE *ic_file = fopen(IC_FILE, "r");
		if(!ic_file)
		{
			fprintf(stderr, "Error: cannot open ASCII IC file %s.\n", IC_FILE);
			return -1;
		}
		if(fgetc(ic_file) == '#')
		{
			char header[1024];
			rewind(ic_file);
			if(!fgets(header, sizeof(header), ic_file) || strncmp(header, "# StePS snapshot:", 16) != 0)
			{
				fprintf(stderr, "Error: unsupported ASCII IC header in %s.\n", IC_FILE);
				fclose(ic_file);
				return -1;
			}
			--N;
		}
		else
			rewind(ic_file);
		read_ascii_ic(ic_file, N, Allocate_memory);
		Allocate_memory = false; //Now the memory is already allocated for the particle data arrays.
	}
	if(IC_FORMAT == 1)
	{
		int files;
		printf("\nThe IC file is in Gadget format.\n");
		fflush(stdout);
		files = 1;      /* number of files per snapshot */
		if(file_exist(IC_FILE) == 0)
		{
			fprintf(stderr, "Error: The %s IC file does not exist!\nExiting.\n", IC_FILE);
			return (-1);
		}
		load_snapshot(IC_FILE, files);
		reordering();
		gadget_format_conversion(Allocate_memory);
		Allocate_memory = false; //Now the memory is already allocated for the particle data arrays.
	}
	#ifdef HAVE_HDF5
	if(IC_FORMAT == 2)
	{
		printf("\nThe IC is in HDF5 format\n");
		fflush(stdout);
		if(file_exist(IC_FILE) == 0)
		{
			fprintf(stderr, "Error: The %s IC file does not exist!\nExiting.\n", IC_FILE);
			return (-1);
		}
		read_hdf5_ic(IC_FILE, Allocate_memory);
		Allocate_memory = false; //Now the memory is already allocated for the particle data arrays.
	}
	#endif
#ifdef POINCARE_DODECAHEDRAL
	// For non-HDF5 IC formats, PDS_Q is not yet allocated or filled.
	// read_hdf5_ic() handles HDF5; here we handle ASCII and Gadget formats.
	if(IC_FORMAT != 2)
	{
		if(!(PDS_Q = (REAL*)malloc(4*N*sizeof(REAL))))
		{
			fprintf(stderr, "Failed to allocate memory for PDS_Q.\nExiting.\n");
			return (-1);
		}
		#ifdef PDS_INTRINSIC
		if(!(PDS_U = (REAL*)malloc(4*N*sizeof(REAL))))
		{
			fprintf(stderr, "Failed to allocate memory for PDS_U.\nExiting.\n");
			exit(-2);
		}
		#endif
		printf("Converting Cartesian IC to S^3 unit quaternions (inverse stereographic projection)...\n");
		fflush(stdout);
		double R = (double)PDS_R_CURV;
		double R2 = R * R;
		for(int i = 0; i < N; i++)
		{
			double cx = (double)x[3*i];
			double cy = (double)x[3*i+1];
			double cz = (double)x[3*i+2];
			double r2 = cx*cx + cy*cy + cz*cz;
			double denom = R2 + r2;
			PDS_Q[4*i]   = (REAL)((R2 - r2) / denom);
			PDS_Q[4*i+1] = (REAL)(2.0 * R * cx / denom);
			PDS_Q[4*i+2] = (REAL)(2.0 * R * cy / denom);
			PDS_Q[4*i+3] = (REAL)(2.0 * R * cz / denom);
		}
		printf("...done.\n");
		fflush(stdout);
	}
#endif
	return 0;//Return 0 if the IC file was loaded successfully
}