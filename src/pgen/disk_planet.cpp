//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file disk_planet.cpp
//! \brief Initializes stratified Keplerian accretion disk in both cylindrical and
//! spherical polar coordinates.  Initial conditions are in vertical hydrostatic eqm.
//! With this code, our goal is to investigate how a planet at zero inclination affects
//! a flat, inclined disk. 

//! To write the source term function, I referred to Sudat Khan's code here:
//! https://github.com/SudatKhan/athena_simulations/blob/main/planet_disk_interaction.cpp

// C headers

// C++ headers
#include <algorithm>  // min
#include <cmath>      // sqrt
#include <cstdlib>    // srand
#include <cstring>    // strcmp()
#include <fstream>
#include <iostream>   // endl
#include <limits>
#include <numeric>    // inner_product
#include <sstream>    // stringstream
#include <stdexcept>  // runtime_error
#include <string>     // c_str()

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../bvals/bvals.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../globals.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../orbital_advection/orbital_advection.hpp"
#include "../parameter_input.hpp"

// save components of L_in and L_out to history file
Real L_in_component(MeshBlock *pmb, int iout);
Real L_out_component(MeshBlock *pmb, int iout);
// saves debugging variables in history file
//Real Num_inner_cells(MeshBlock *pmb, int iout);
//Real get_M_in(MeshBlock *pmb, int iout); 

namespace {
void GetCylCoord(Coordinates *pco,Real &rad,Real &phi,Real &z,int i,int j,int k);
Real DenProfileCyl(const Real rad, const Real phi, const Real z);
Real gapProfile(const Real rad, const Real phi); // density gap profile
Real PoverR(const Real rad, const Real phi, const Real z);
Real VelProfileCyl(const Real rad, const Real phi, const Real z);
// custom helper function for the tilted disk
void GetDenVelTilted(Real r, Real theta, Real phi, Real beta, Real &den,
                Real &vr, Real &vtheta, Real &vphi);
void GetVr0Tilted(Real r, Real theta, Real phi, Real beta, Real &vr);
void GetVgh1Tilted(Real r_gh, Real r_ac, Real theta, Real phi,
    Real W, Real vr_ac, Real vtheta_ac, Real vphi_ac,
    Real &vr_gh1, Real &vtheta_gh1, Real &vphi_gh1);
// custom helper functions used in, eg, Mesh::UserWorkInLoop
void SphToCart(Real r, Real theta, Real phi, Real &x, Real &y, Real &z);
void VelSphToCart(Real theta, Real phi, Real vr, Real vtheta, Real vphi,
	       	Real &vx, Real &vy, Real &vz);
void VelCartToSph(Real theta, Real phi, Real vx, Real vy, Real vz,
                Real &vr, Real &vtheta, Real &vphi);
// helper function for wave-killing
Real R_wavekill(Real r); 
// functions for reading a gap profile from a text file
void Load_gap_Table(const std::string& fname);
Real gap_from_Table(Real r);

}
namespace {
// problem parameters which are useful to make global to this file
Real gm0, r0, rho0, dslope, p0_over_r0, pslope, gamma_gas;
// Real R_gap, Delta_gap, depth_gap; // gapped density profile parameters
Real dfloor;
Real Omega0;
Real alpha_const; // alpha viscosity parameter
Real r_in, r_out; // inner and outer radii of disk
Real q, b; // planet mass ratio and softening radius, respectively

// arrays containing the (mass-weighted-average) v_r(r) and
// Sigma(r); 1024 is an arbitrary size and should be > N_r
Real vrs_avg[1024] = {}; // set all elements to 0
Real rhos_avg[1024] = {}; // set all elements to 0
// surface ``integral'' of sin(theta) (used in weighted average)
Real int_sintheta[1024] = {};

// wave-killing parameters
// interior boundaries of inner and outer wave-killing zones
Real r_iwkz, r_owkz;
// coefficient on damping timescale (tau)
Real tau_coeff;

// parameters relevant to tilt profile
bool fix_W_in;
Real W_in; // inner inclination 
Real W_out; // outer inclination of disk
// variables used for calculating Lhat
Real N_mbs; // (global) number of MeshBlocks in the sim
Real Sigma_in; // surface density at r_in
Real L_in[3] = {0.0, 0.0, 1.0}; // ang mom vector (Cartesian) at r_in
Real L_out[3] = {0.0, 0.0, 1.0}; // ang mom vector (Cartesian) at r_out

// parameters for reading in gap profile
std::vector<Real> gap_table_r;
std::vector<Real> gap_table_val;
std::string gap_file;
bool use_gap;
// parameters for Jiaru's gap profile
Real r_gap_a, r_gap_b, del_a, del_b, depth_gap;
bool run_jiaru_type; // replicate one of Jiaru's sims

bool extrap_BCs; // toggle extrapolated BCs
} 

// User-defined boundary conditions for disk simulations
void DiskInnerX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,FaceField &b,
                 Real time, Real dt,
                 int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void DiskOuterX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,FaceField &b,
                 Real time, Real dt,
                 int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void DiskInnerX2(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,FaceField &b,
                 Real time, Real dt,
                 int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void DiskOuterX2(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,FaceField &b,
                 Real time, Real dt,
                 int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void DiskInnerX3(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,FaceField &b,
                 Real time, Real dt,
                 int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void DiskOuterX3(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,FaceField &b,
                 Real time, Real dt,
                 int il, int iu, int jl, int ju, int kl, int ku, int ngh);
// User-defined functions
void alpha_viscosity(HydroDiffusion *phdif, MeshBlock *pmb,
              const AthenaArray<Real> &prim,const AthenaArray<Real> &bcc,
              int is, int ie, int js, int je,int ks, int ke);
void PlanetPotential(MeshBlock *pmb, const Real time, const Real dt,
              const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
              const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
              AthenaArray<Real> &cons_scalar);
void WaveKilling(MeshBlock *pmb, const Real time, const Real dt,
              const AthenaArray<Real> &prim, AthenaArray<Real> &cons);
void MySourceTerms(MeshBlock *pmb, const Real time, const Real dt,
              const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
              const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
              AthenaArray<Real> &cons_scalar);

//========================================================================================
//! \fn void Mesh::InitUserMeshData(ParameterInput *pin)
//! \brief Function to initialize problem-specific data in mesh class.  Can also be used
//! to initialize variables which are global to (and therefore can be passed to) other
//! functions in this file.  Called in Mesh constructor.
//========================================================================================

void Mesh::InitUserMeshData(ParameterInput *pin) {
  // Get parameters for gravitatonal potential of central point mass
  gm0 = pin->GetOrAddReal("problem","GM",0.0);
  r0 = pin->GetOrAddReal("problem","r0",1.0);

  // Get parameters for initial density and velocity
  rho0 = pin->GetReal("problem","rho0");
  dslope = pin->GetOrAddReal("problem","dslope",0.0);

  // Get parameters for Gaussian (or "basic") density profile
  // R_gap     =  pin->GetOrAddReal("problem","R_gap",r0);
  // depth_gap = pin->GetOrAddReal("problem","depth_gap",1.0); // default is no gap
  // Delta_gap = pin->GetOrAddReal("problem","Delta_gap",0.1);

  // Get parameter for viscosity
  alpha_const = pin->GetReal("problem","alpha_const");
  // Get parameters for mass ratio and softening radius
  q = pin->GetOrAddReal("problem","q",0.0);
  b = pin->GetReal("problem","b");

  /* Get parameters for wave-killing */
  // interior boundaries of wave-killing zones
  // (default is no wkzs)
  r_iwkz = pin->GetOrAddReal("problem", "r_iwkz", 0.);
  r_owkz = pin->GetOrAddReal("problem", "r_owkz", 10.);
  // coefficient on damping timescale
  tau_coeff = pin->GetReal("problem", "tau_coeff");

  // Get parameters of initial pressure and cooling parameters
  if (NON_BAROTROPIC_EOS) {
    p0_over_r0 = pin->GetOrAddReal("problem","p0_over_r0",0.0025);
    pslope = pin->GetOrAddReal("problem","pslope",0.0);
    gamma_gas = pin->GetReal("hydro","gamma");
  } else {
    p0_over_r0=SQR(pin->GetReal("hydro","iso_sound_speed"));
    pslope = pin->GetOrAddReal("problem","pslope",0.0);
  }
  Real float_min = std::numeric_limits<float>::min();
  dfloor=pin->GetOrAddReal("hydro","dfloor",(1024*(float_min)));

  Omega0 = pin->GetOrAddReal("orbital_advection","Omega0",0.0);

  // inner and outer disk radius
  r_in = pin->GetOrAddReal("problem", "r_in", 0.5);
  r_out = pin->GetOrAddReal("problem", "r_out", 2.0);

  // variables for setting boundary conditions
  fix_W_in = pin->GetOrAddBoolean("problem", "fix_W_in", false); 
  W_in = pin->GetOrAddReal("problem", "W_in", 0.0);
  W_out = pin->GetOrAddReal("problem", "W_out", 0.0);
  L_in[0] = -std::sin(W_in);
  L_in[2] = std::cos(W_in); 
  L_out[0] = -std::sin(W_out);
  L_out[2] = std::cos(W_out);

  gap_file  = pin->GetOrAddString("problem", "gap_profile_file", "gap_Profile.dat");
  use_gap = pin->GetOrAddBoolean("problem", "use_gap", false);
  run_jiaru_type = pin->GetOrAddBoolean("problem", "run_jiaru_type", false);
  extrap_BCs = pin->GetOrAddBoolean("problem", "extrap_BCs", false);

  // parameters for Jiaru's gap profile
  r_gap_a   = pin->GetOrAddReal("problem","r_gap_a",1.0);
  r_gap_b   = pin->GetOrAddReal("problem","r_gap_b",2.0);
  del_a     = pin->GetOrAddReal("problem","del_a",0.1);
  del_b     = pin->GetOrAddReal("problem","del_b",0.2);
  depth_gap = pin->GetOrAddReal("problem","depth_gap",19.0);
  // used for debugging Lhat calculation
 // num_inner_cells = 0;
 // M_in = 0;
  // used for history output functions
  N_mbs = 1;

  // enroll user-defined boundary condition
  if (mesh_bcs[BoundaryFace::inner_x1] == GetBoundaryFlag("user")) {
    EnrollUserBoundaryFunction(BoundaryFace::inner_x1, DiskInnerX1);
  }
  if (mesh_bcs[BoundaryFace::outer_x1] == GetBoundaryFlag("user")) {
    EnrollUserBoundaryFunction(BoundaryFace::outer_x1, DiskOuterX1);
  }
  if (mesh_bcs[BoundaryFace::inner_x2] == GetBoundaryFlag("user")) {
    EnrollUserBoundaryFunction(BoundaryFace::inner_x2, DiskInnerX2);
  }
  if (mesh_bcs[BoundaryFace::outer_x2] == GetBoundaryFlag("user")) {
    EnrollUserBoundaryFunction(BoundaryFace::outer_x2, DiskOuterX2);
  }
  if (mesh_bcs[BoundaryFace::inner_x3] == GetBoundaryFlag("user")) {
    EnrollUserBoundaryFunction(BoundaryFace::inner_x3, DiskInnerX3);
  }
  if (mesh_bcs[BoundaryFace::outer_x3] == GetBoundaryFlag("user")) {
    EnrollUserBoundaryFunction(BoundaryFace::outer_x3, DiskOuterX3);
  }

  // enroll user-defined functions
  EnrollViscosityCoefficient(alpha_viscosity);
  // below function includes both planet potential + wave-killing
  EnrollUserExplicitSourceFunction(MySourceTerms);

  // save L_in and debugging variables to history file
  //AllocateUserHistoryOutput(6);
  //EnrollUserHistoryOutput(0, L_in_component, "Lx_in");
  //EnrollUserHistoryOutput(1, L_in_component, "Ly_in");
  //EnrollUserHistoryOutput(2, L_in_component, "Lz_in");
  //EnrollUserHistoryOutput(3, L_out_component, "Lx_out");
  //EnrollUserHistoryOutput(4, L_out_component, "Ly_out");
  //EnrollUserHistoryOutput(5, L_out_component, "Lz_out");
  // debugging output
  //EnrollUserHistoryOutput(3, Num_inner_cells, "Ncells_in");
  //EnrollUserHistoryOutput(4, get_M_in, "M_in");

  // allow L_in and Sigma_in to be saved in the restart file
  AllocateRealUserMeshDataField(2);
  ruser_mesh_data[0].NewAthenaArray(1);
  ruser_mesh_data[1].NewAthenaArray(3);
  ruser_mesh_data[0](0) = 0.0;
  ruser_mesh_data[1](0) = 0.0;
  ruser_mesh_data[1](1) = 0.0;
  ruser_mesh_data[1](2) = 1.0;

  return;
}

// Allocate user output variables (each cell has a value for each
// such variable).
void MeshBlock::InitUserMeshBlockData(ParameterInput *pin)
{
    AllocateUserOutputVariables(1);
    return;
}

//========================================================================================
//! \fn void MeshBlock::ProblemGenerator(ParameterInput *pin)
//! \brief Initializes Keplerian accretion disk.
//========================================================================================

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  Real rad(0.0), z(0.0); // only used in non-barotropic case
  Real den, vel;
  Real vr(0.0), vtheta(0.0), vphi(0.0); // v's spherical components
  Real r, theta, phi;
  Real gap_R; // density gap profile
  Real W_r; // initial tilt at arbitrary radius r

  Load_gap_Table(gap_file);

  OrbitalVelocityFunc &vK = porb->OrbitalVelocity;
  //  Initialize density and momenta
  for (int k=ks; k<=ke; ++k) {
    phi = pcoord->x3v(k);
    for (int j=js; j<=je; ++j) {
      theta = pcoord->x2v(j);
      for (int i=is; i<=ie; ++i) {
        r = pcoord->x1v(i);
        
        // flat version
        //GetCylCoord(pcoord,rad,phi,z,i,j,k); // convert to cylindrical coordinates
            //gap_R = gapProfile(rad,phi);
        //den = DenProfileCyl(rad,phi,z) / gap_R; // apply gap profile
            //vel = VelProfileCyl(rad,phi);

        // W_in = 0;
        // set tilt at this radius
        if (run_jiaru_type)
            W_r = (W_out-W_in)/(r_out-r_in) * (r-r_in) + W_in; // linear W(r)
        else
            W_r = W_out; // flat, inclined plate
        
        // get background values of density and velocity
        GetDenVelTilted(r, theta, phi, W_r, den, vr, vtheta, vphi);
        
        // apply gap profile
        gap_R = gapProfile(r,phi);
        if (!run_jiaru_type) {
            // if not using Jiaru's gap, try initializing Sigma using 2D result
            gap_R = gap_from_Table(r);
        }
        if (use_gap)
            den /= gap_R; 

        if (porb->orbital_advection_defined) {
          vel = 0.;
          vel -= vK(porb, r, theta, phi);
        }
        phydro->u(IDN,k,j,i) = den;
        phydro->u(IM1,k,j,i) = den*vr; //0.0;
        if (std::strcmp(COORDINATE_SYSTEM, "cylindrical") == 0) {
          phydro->u(IM2,k,j,i) = den*vel;
          phydro->u(IM3,k,j,i) = 0.0;
        } else if (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") == 0) {
          phydro->u(IM2,k,j,i) = den*vtheta; // 0.0;
          phydro->u(IM3,k,j,i) = den*vphi; // den*vel;
        }

        if (NON_BAROTROPIC_EOS) {
          Real p_over_r = PoverR(rad,phi,z);
          phydro->u(IEN,k,j,i) = p_over_r*phydro->u(IDN,k,j,i)/(gamma_gas - 1.0);
          phydro->u(IEN,k,j,i) += 0.5*(SQR(phydro->u(IM1,k,j,i))+SQR(phydro->u(IM2,k,j,i))
                                       + SQR(phydro->u(IM3,k,j,i)))/phydro->u(IDN,k,j,i);
        }
      } // end i loop
    } // end j loop
  } // end k loop

  return;
}

// at the end of each cycle, calculate this mesh/core's total L_in 
// and Sigma_in, then calculate+store the global L_in and Sigma_in.
// also calculates the mass-weighted-average v_r(r) and rho(r) (assuming 
// uniform spacing in theta and phi).
void Mesh::UserWorkInLoop() {

  // this mesh's contribution to the ang mom (L) vector at r_in
  // (by "mesh", I mean the set of MeshBlocks on a particular
  // process, NOT the whole sim domain)
  // WARNING: L is in Cartesian coordinates.
  Real mesh_L_in[3] = {0.0, 0.0, 0.0};
  // this mesh's contribution to Sigma_in
  Real mesh_Sigma_in = 0.0;
  
  /* variables used for calculating vrs_avg */
  // this mesh's contribution to the global vrs_avg array
  constexpr int vrs_avg_size = sizeof(vrs_avg) / sizeof(vrs_avg[0]);
  Real mesh_vrs_avg[vrs_avg_size] = {}; // set all elements to 0
  Real mesh_rhos_avg[vrs_avg_size] = {};
  Real mesh_int_sintheta[vrs_avg_size] = {};
  int global_i; // global radial index
  // global number of theta and phi cells
  int global_N_theta = mesh_size.nx2;
  int global_N_phi = mesh_size.nx3;

  // debugging
  //printf("global_N_phi = %.1e \n", global_N_phi);
  //printf("global_N_theta = %.1e \n", global_N_theta);
  
  // variables that are updated for every MeshBlock (mb) 
  Real den;
  Real r, theta, phi, vr, vtheta, vphi;
  Real dr, dtheta, dphi; // grid spacing
  Real dV; // volume element
  Real x, y, z, vx, vy, vz;

  // debugging variables
  //Real mesh_Ncells_in = 0; // number of cells at r_in (this mesh)
  //Real mesh_M_in = 0; // mass at r_in (this mesh)
  Real mesh_N_mbs = nblocal; // number of MeshBlocks (this mesh)
 
  // this loop calculates this mesh's contribution to vrs_avg
  for (int b=0; b<nblocal; ++b) {
    MeshBlock *pmb = my_blocks(b);
    // primitive variables
    // AthenaArray<Real> &w = pmb->phydro->w;
    // conservative variables
    AthenaArray<Real> &u = pmb->phydro->u;

    // indices of theta and phi boundaries
    int jl = pmb->js, ju = pmb->je;
    int kl = pmb->ks, ku = pmb->ke;

    //global_N_phi = pmb->pmy_mesh->mesh_size.nx3;

    // calculate contributions to vrs_avg in inner wave-killing zone
    for (int i=pmb->is; i<=pmb->ie; i++) {
    	r = pmb->pcoord->x1v(i);
    	if (r > r_iwkz) 
            break;
    	global_i = (pmb->loc.lx1 * pmb->block_size.nx1) + (i - pmb->is);
    	for (int j=jl; j<=ju; j++) {
	    theta = pmb->pcoord->x2v(j);
            for (int k=kl; k<=ku; k++) {
		// phydro->u are the conserved variables
		// (sin(theta) factor comes from dOmega) 
		mesh_rhos_avg[global_i] += u(IDN,k,j,i)*sin(theta);
	    	mesh_vrs_avg[global_i] += u(IM1,k,j,i)*sin(theta);
    	        mesh_int_sintheta[global_i] += sin(theta);
	    }
	}
    //printf("ju-th IM1 (inner wkz) = %.1e \n", w(IM1,k,ju,i));
    //printf("mesh_vrs_avg[i] (inner wkz) = %.1e \n", mesh_vrs_avg[i]);
    } // end i loop (inner wkz)

    // calculate contributions to vrs_avg in outer wave-killing zone
    for (int i=pmb->ie; i>=pmb->is; i--) {
        r = pmb->pcoord->x1v(i);
        if (r < r_owkz)
            break;
        global_i = (pmb->loc.lx1 * pmb->block_size.nx1) + (i - pmb->is);
        for (int j=jl; j<=ju; j++) {
	    theta = pmb->pcoord->x2v(j);
            for (int k=kl; k<=ku; k++) {
		mesh_rhos_avg[global_i] += u(IDN,k,j,i)*sin(theta);
                mesh_vrs_avg[global_i] += u(IM1,k,j,i)*sin(theta);
                mesh_int_sintheta[global_i] += sin(theta);
            }
        }
    } // end i loop (outer wkz)
  } // end b loop (vrs_avg) 

  // this loop calculates this mesh's contribution to L(r_in)
  for (int b=0; b<nblocal; ++b) {
    MeshBlock *pmb = my_blocks(b);
    // conserved variables
    AthenaArray<Real> &u = pmb->phydro->u;

    // debugging
    // printf("b= %d \n", b);
    //printf("mb_in= %.2f \n", pmb->pcoord->x1f(i));

    // ignore MeshBlocks (mbs) that don't include r_in
    if (pmb->loc.lx1 != 0) {
	continue;
    }
    // index of r_in in r direction
    int i = pmb->is;
    // r of the volume-weighted center
    r = pmb->pcoord->x1v(i);
    // indices of theta boundaries
    int jl = pmb->js, ju = pmb->je;
    // indices of phi boundaries
    int kl = pmb->ks, ku = pmb->ke;
    // grid spacing at r_in (assuming uniform angular spacing)
    dr = pmb->pcoord->x1v(i+1) - r;
    dtheta = pmb->pcoord->x2v(jl+1) - pmb->pcoord->x2v(jl); 
    dphi = pmb->pcoord->x3v(kl+1) - pmb->pcoord->x3v(kl);  

    // debugging
    //printf("i= %d \n", i);
    //printf("r=%.2f \n", r);

    // adds this mb's L_in to the mesh's L_in,
    // and similarly for Sigma_in
    for (int j=jl; j<=ju; j++) {
      theta = pmb->pcoord->x2v(j);
      for (int k=kl; k<=ku; k++) {
	    phi = pmb->pcoord->x3v(k);

        den = u(IDN,k,j,i);
	    vr = u(IM1,k,j,i) / den;
	    vtheta = u(IM2,k,j,i) / den;
	    vphi = u(IM3,k,j,i) / den;

        SphToCart(r, theta, phi, x, y, z);
        VelSphToCart(theta, phi, vr, vtheta, vphi,
	        vx, vy, vz);

	// dL = dm(r x v)
	dV = r*r * std::sin(theta) * dr * dtheta * dphi;
	mesh_L_in[0] += den*dV * (y*vz - z*vy);
	mesh_L_in[1] += den*dV * (z*vx - x*vz);
	mesh_L_in[2] += den*dV * (x*vy - y*vx);

	mesh_Sigma_in += (r / (2.*M_PI)) * \
			den*std::sin(theta)*dtheta*dphi;
      }
    } // end of j,k loop within this mb

    // debugging
    // printf("mesh_Ncells_in= %.1f \n", mesh_Ncells_in);

  } // end b loop (L_in)

  #ifdef MPI_PARALLEL
      // send avg arrays to all cores/processes
      MPI_Allreduce(&mesh_rhos_avg, &rhos_avg, vrs_avg_size, \
                      MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
      MPI_Allreduce(&mesh_vrs_avg, &vrs_avg, vrs_avg_size, \
		      MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
      MPI_Allreduce(&mesh_int_sintheta, &int_sintheta, vrs_avg_size, \
                      MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
      // send L_in to all cores/processes
      MPI_Allreduce(&mesh_L_in, &L_in, 3, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
      MPI_Allreduce(&mesh_Sigma_in, &Sigma_in, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);

      // N_mbs is used in the history output functions
      MPI_Allreduce(&mesh_N_mbs, &N_mbs, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
      
  #else // if only using one core
      std::copy(mesh_rhos_avg, mesh_rhos_avg+vrs_avg_size, rhos_avg);
      std::copy(mesh_vrs_avg, mesh_vrs_avg+vrs_avg_size, vrs_avg);
      std::copy(mesh_int_sintheta, mesh_int_sintheta+vrs_avg_size, int_sintheta);
      std::copy(mesh_L_in, mesh_L_in+3, L_in);
      Sigma_in = mesh_Sigma_in;
      // L_in = mesh_L_in; // sloppy imo
      //num_inner_cells = mesh_Ncells_in;
      // printf("1 core, num_inner_cells= %.1f \n", mesh_Ncells_in);
  #endif

  for (int idx = 0; idx < vrs_avg_size; idx++) {
      // take weighted average of vr, Sigma over (theta, phi)
      if (rhos_avg[idx] > 0) {
	 // at this point, rhos_avg contains \sum(rho*sintheta)
	 vrs_avg[idx] /= rhos_avg[idx];
      	 rhos_avg[idx] /= int_sintheta[idx];
      }
  }
  
  // save Sigma_in, L_in to restart file
  ruser_mesh_data[0](0) = Sigma_in;
  for (int i = 0; i < 3; i++) {
      ruser_mesh_data[1](i) = L_in[i];
  }
  return;
}

// Calculate user-defined output variables.
void MeshBlock::UserWorkBeforeOutput(ParameterInput *pin)
{
  for(int k=ks; k<=ke; k++) {
    for(int j=js; j<=je; j++) {
      for(int i=is; i<=ie; i++) {
        // mass/time in the radial direction
	// (rate = flux * area)
	user_out_var(0,k,j,i) = phydro->flux[X1DIR](IDN,k,j,i)*pcoord->GetFace1Area(k, j, i);
   	// momentum1 (p_R)/time in the radial direction
	// user_out_var(1,k,j,i) = phydro->flux[X1DIR](IM1,k,j,i)*pcoord->GetFace1Area(k, j, i);
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! alpha viscosity

void alpha_viscosity(HydroDiffusion *phdif, MeshBlock *pmb,
              const AthenaArray<Real> &prim,const AthenaArray<Real> &bcc,
              int is, int ie, int js, int je,int ks, int ke){
  Real rad(0.0), phi(0.0), z(0.0);
  Real cs2, vK, nu_v;
  Real r; // used in spherical case

  if (std::strcmp(COORDINATE_SYSTEM, "cylindrical") == 0) {
	  for (int k = pmb->ks; k <= pmb->ke; ++k) {
	  // for (int k = pmb->ks-2; k <= pmb->ke+2; ++k) {
	    for (int j = pmb->js-2; j <= pmb->je+2; ++j) {
	#pragma omp simd
	      for (int i = pmb->is-2; i <= pmb->ie+2; ++i) {
	       // printf("i= %1d \n", i);
	        //printf("j=%1d \n",j);
	        //printf("k=%1d \n",k);
	        GetCylCoord(pmb->pcoord,rad,phi,z,i,j,k);
	        rad   = std::sqrt(rad*rad+z*z);
	        cs2   = p0_over_r0 * std::pow(rad, pslope); // * (1 + 0.5*pslope*std::pow(z/rad,2));
	        vK    = std::sqrt(gm0/rad);
	        //alpha_R = alphaProfile(0.5*(r_gap_a+r_gap_b),phi,z);
		nu_v  = alpha_const* cs2 / (vK/rad);
	        //nu_v  = alpha_0* cs2 / (vK/rad);
	        //printf("%1.9f \n",nu_v);
	        phdif->nu(HydroDiffusion::DiffProcess::iso,k,j,i) = nu_v;
	      }
	    }
	  }
  } else if (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") == 0) {
	  for (int i = pmb->is-2; i <= pmb->ie+2; ++i) {
	    r = pmb->pcoord->x1v(i);
	    for (int j = pmb->js-2; j <= pmb->je+2; ++j) {
	#pragma omp simd
	      for (int k = pmb->ks-2; k <= pmb->ke+2; ++k) {
		//GetCylCoord(pmb->pcoord,rad,phi,z,i,j,k);
	        //rad   = std::sqrt(rad*rad+z*z);
		cs2   = p0_over_r0 * std::pow(r, pslope); // * (1 + 0.5*pslope*std::pow(z/rad,2));
	        vK    = std::sqrt(gm0/r);
	        //alpha_R = alphaProfile(0.5*(r_gap_a+r_gap_b),phi,z);
	        nu_v  = alpha_const* cs2 / (vK/r);
	        //nu_v  = alpha_0* cs2 / (vK/rad);
	        //printf("%1.9f \n",nu_v);
	        phdif->nu(HydroDiffusion::DiffProcess::iso,k,j,i) = nu_v;
	      }
	    }
	  }
   }

  return;
}

/*
 * Helper function for PlanetPotential(). Given the arbitrary coordinates (x,y,z),
 * the gravitational perturber's coordinates (xp,yp), the softening radius 
 * (d_soft), and the perturber's mass (gm), add the perturber's contribution 
 * to the gravitational acceleration (gx,gy,gz).
 */
void AddGOneObject(Real x, Real y, Real z, Real xp, Real yp, 
		Real &gx, Real &gy, Real &gz, Real d_soft, Real gm) {
  // get displacement vector
  Real dx = x-xp;
  Real dy = y-yp;
  Real dz = z; // assume perturber is in z=0 plane
  Real d = sqrt(dx*dx + dy*dy + dz*dz);
  
  // calculate acceleration from (softened) gravity:
  // vec{g} = -GM/(d^2+b^2)^(3/2) * vec{d}
  Real g = -gm / pow(d*d + d_soft*d_soft, 1.5);
  gx += dx * g;
  gy += dy * g;
  gz += dz * g;
  return;
}

//----------------------------------------------------------------------------------------
//! source term function for the planet's (softened) gravitational potential
void PlanetPotential(MeshBlock *pmb, const Real time, const Real dt,
              const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
              const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
              AthenaArray<Real> &cons_scalar) {

    Real r,theta,phi,x,y,z; // spherical and Cartesian coords of this cell
    Real xp, yp; // Cartesian coords of planet
    Real gx, gy, gz; // Cartesian components of grav. acceleration
    Real gr, gtheta, gphi; // spherical components of grav. acceleration

    // calculate planet's position
    Real period = 2.*M_PI*pow(r0,1.5) / sqrt(gm0);
    Real phip = 2.*M_PI * (time/period);
    xp = r0*cos(phip);
    yp = r0*sin(phip);

    // change planet's mass with time
    //Real qt = std::min(time/200 * q, q); 

    // apply gravity at each cell in domain
    for (int k = pmb->ks; k <= pmb->ke; ++k) {
        phi = pmb->pcoord->x3v(k);
    	for (int j = pmb->js; j <= pmb->je; ++j) {
           theta = pmb->pcoord->x2v(j);
           for (int i = pmb->is; i <= pmb->ie; ++i) {
               r = pmb->pcoord->x1v(i);
               gx=0.; gy=0.; gz=0.;

	       SphToCart(r, theta, phi, x, y, z);
	       AddGOneObject(x, y, z, xp, yp,
                	gx, gy, gz, b, q);
	       // convert the acceleration vector to spherical coords
	       VelCartToSph(theta, phi, gx, gy, gz, gr, gtheta, gphi);

	       // add forces to conserved momenta quantities
               cons(IM1,k,j,i) += prim(IDN,k,j,i)*gr*dt;
               cons(IM2,k,j,i) += prim(IDN,k,j,i)*gtheta*dt;
	       cons(IM3,k,j,i) += prim(IDN,k,j,i)*gphi*dt;
	   
	       // low priority: add code for if NON_BAROTROPIC_EOS is true
	   }
	}
    }

    if (NON_BAROTROPIC_EOS)
        printf("WARNING: PlanetPotential() doesn't " 
	  "account for non-barotropic EOS (yet)");
    return;
}

//----------------------------------------------------------------------------------------
//! source term function for wave-killing at the domain boundaries (adapted from
// Dempsey+ 2020, Eq. 59) --- adapted from Claude's implementation
void WaveKilling(MeshBlock *pmb, const Real time, const Real dt,
               const AthenaArray<Real> &prim, AthenaArray<Real> &cons) {

    if (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") != 0) return;

    Real r; // radius
    Real Sigma, vr; 
    Real vr_tgt; // target value to damp to
    Real tau; // local damping timescale for wave-killing
    Real R_r; // wave-killing kernel
    Real damp_term; // used for damping; has the form 1-e^(-R(r)*dt/tau)
    int global_i; // global radial index

    for (int i=pmb->is; i<=pmb->ie; ++i) {
        r = pmb->pcoord->x1v(i);
        R_r = R_wavekill(r);
        if (R_r == 0.0) continue;  // outside both wave-killing zones
            
        global_i = (pmb->loc.lx1 * pmb->block_size.nx1) + (i - pmb->is);
	// if vr_avg of r_in hasn't been set yet, skip damping
	if (vrs_avg[global_i] == 0.) break;
	vr_tgt = vrs_avg[global_i];

        tau = tau_coeff * std::pow(r/r0, 1.5) / std::sqrt(gm0);
	damp_term = 1. - std::exp(-R_r * dt/tau);
	    
	for (int j=pmb->js; j<=pmb->je; ++j) {
	    for (int k=pmb->ks; k<=pmb->ke; ++k) {
	   	Sigma = prim(IDN,k,j,i);
	        vr = prim(IM1,k,j,i);
		// exact/analytic expression for damping
	        cons(IM1,k,j,i) += Sigma * damp_term * (vr_tgt - vr);
	    } // end k loop
          } // end j loop
       } // end i loop
    return;
}

//----------------------------------------------------------------------------------------
//! Contains all user-defined source terms
void MySourceTerms(MeshBlock *pmb, const Real time, const Real dt,
               const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
               const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
               AthenaArray<Real> &cons_scalar) {
    PlanetPotential(pmb, time, dt, prim, prim_scalar, bcc, cons, cons_scalar);
    WaveKilling(pmb, time, dt, prim, cons);
    return;
}

namespace { 
// Helper function that "sets" the wave-killing zones.
// Given radius r, return R(r) (as defined in Eq. 59 in Dempsey, Lee, & Lithwick 2020).
// This function is 1 at the domain boundaries, 0 at the interior wave-killing zone
// boundaries, and 0 everywhere else.
Real R_wavekill(Real r) {

    Real R_r = 0.;

    if (r >= r_in and r <= r_iwkz)
        R_r = SQR(r_iwkz - r) / SQR(r_iwkz - r_in);
    else if (r >= r_owkz and r <= r_out)
	R_r = SQR(r - r_owkz) / SQR(r_out - r_owkz);

    return R_r;
}
} // helper function for wave-killing


/*
 * Saves components of L_in to history file; see Mesh::InitUserMeshData.
 */
Real L_in_component(MeshBlock *pmb, int iout) {
  return L_in[iout] / N_mbs;
}

/*
 * Saves components of L_out to history file; should be constant.
 */
Real L_out_component(MeshBlock *pmb, int iout) {
  return L_out[iout-3] / N_mbs;
}

/*
 * Saves the number of cells at r_in to history file. 
 */
//Real Num_inner_cells(MeshBlock *pmb, int iout) {
  //return num_inner_cells / N_mbs;
//}

/*
 * Returns the mass contained within the shell at r_in.
 */
//Real get_M_in(MeshBlock *pmb, int iout) {
  //return M_in / N_mbs;
//}

// namespace for custom helper functions, eg,
// coordinate transformations
namespace {

/*
 * Converts spherical coordinates to Cartesian.
 *
 * r,theta,phi: spherical coordinates
 * x,y,z: references to the (Cartesian) coordinates you're setting
 */
void SphToCart(Real r, Real theta, Real phi, Real &x, Real &y, Real &z) { 
  x = r * std::sin(theta) * std::cos(phi);
  y = r * std::sin(theta) * std::sin(phi);
  z = r * std::cos(theta);
  
  return;

}

/**
 * Converts Cartesian coordinates to spherical.
 *
 * x,y,z: Cartesian coordinates
 * r,theta,phi: references to the spherical coordinates you're setting
 */
void CartToSph(Real x, Real y, Real z, Real &r, Real &theta, Real &phi) {

  r = std::sqrt(x*x + y*y + z*z);
  theta = std::atan2(std::hypot(x,y), z); // range: [0, pi]
  phi = std::atan2(y, x); // range: [-pi, pi]

  return;

}

/**
* Converts a spherical velocity vector to Cartesian coordinates. Note that 
* this requires the position vector's theta and phi coordinates.
*/
void VelSphToCart(Real theta, Real phi, Real vr, Real vtheta, Real vphi,
	       	Real &vx, Real &vy, Real &vz) {

  // spherical unit vectors  
  std::vector<Real> rHat = 
      {std::sin(theta)*std::cos(phi), std::sin(theta)*std::sin(phi), std::cos(theta)};
  std::vector<Real> thetaHat = 
      {std::cos(theta)*std::cos(phi), std::cos(theta)*std::sin(phi), -std::sin(theta)};
  std::vector<Real> phiHat = {-std::sin(phi), std::cos(phi), 0};

  // Cartesian velocity vector (v = sum over v_i * ihat)
  vx = vr*rHat[0] + vtheta*thetaHat[0] + vphi*phiHat[0];
  vy = vr*rHat[1] + vtheta*thetaHat[1] + vphi*phiHat[1];
  vz = vr*rHat[2] + vtheta*thetaHat[2] + vphi*phiHat[2];

  return;

}

/**
* Converts a Cartesian velocity vector to spherical coordinates. Note that
* this requires the position vector's theta and phi coordinates.
*/
void VelCartToSph(Real theta, Real phi, Real vx, Real vy, Real vz,
	       	Real &vr, Real &vtheta, Real &vphi) {

  // Cartesian velocity vector
  std::vector<Real> vCart = {vx, vy, vz};

  // spherical unit vectors
  std::vector<Real> rHat =
      {std::sin(theta)*std::cos(phi), std::sin(theta)*std::sin(phi), std::cos(theta)};
  std::vector<Real> thetaHat =
      {std::cos(theta)*std::cos(phi), std::cos(theta)*std::sin(phi), -std::sin(theta)};
  std::vector<Real> phiHat = {-std::sin(phi), std::cos(phi), 0};

  //vr = std::inner_product(vCart.begin(), vCart.end(), rHat.begin(), 0);
  //vtheta = std::inner_product(vCart.begin(), vCart.end(), thetaHat.begin(), 0);
  //vphi = std::inner_product(vCart.begin(), vCart.end(), phiHat.begin(), 0);

  // eg, vr = dot product of r-hat with position vector
  vr = vx*rHat[0] + vy*rHat[1] + vz*rHat[2];
  vtheta = vx*thetaHat[0] + vy*thetaHat[1] + vz*thetaHat[2];
  vphi = vx*phiHat[0] + vy*phiHat[1] + vz*phiHat[2];

  // debugging
  //printf("vphi from VCTS: %.2f \n",vphi);

  return;

}

/**
 * Converts spherical coordinates to cylindrical.
 * (Unlike GetCylCoord(), this function allows you to
 * input an arbitrary set of spherical coordinates.)
 *
 * r,theta,phi: spherical coordinates
 * R,Phi,z: references to the (cylindrical) coordinates you're setting
 */
void SphToCyl(Real r, Real theta, Real phi, Real &R, Real &Phi, Real &z) {
  R = r * std::sin(theta);
  Phi = phi;
  z = r * std::cos(theta);

  return;

}

/**
 * Rotate a vector (in Cartesian coordinates) by the angle `beta` about the y-axis.
 * (We're rotating the xz-plane counterclockwise; e.g., the point (1,0) becomes
 * (0,1) after a 90-degree rotation.)
 *
 * x,y,z: references to the Cartesian coordinates you're changing
 * beta: the angle by which you're rotating the vector
 */
void RotateAroundY(Real &x, Real &y, Real &z, Real beta) {

  Real x_new, z_new; // x,z coords of rotated vector

  // apply rotation around y-axis
  x_new = std::cos(beta)*x - std::sin(beta)*z;
  z_new = std::sin(beta)*x + std::cos(beta)*z;

  x = x_new;
  z = z_new;

  return;
}

//----------------------------------------------------------------------------------------
//! computes cylindrical radial velocity (v_R) for a 3D disk in steady-state, given the
// disk-frame coordinates (rad, phi, z)

Real VRProfileCyl(const Real rad, const Real phi, const Real z) {
  Real p_over_r = PoverR(rad, phi, z);
  Real vK = std::sqrt(gm0/rad);
  Real z_over_H = z / std::sqrt(p_over_r) * (vK/rad); // H=cs/Omega_K, approximately
  Real vR = -alpha_const*p_over_r/vK * (-3 + 4.5*SQR(z_over_H));
  return vR;
}

/**
 * Given a set of spherical coordinates and a rotation angle `beta`,
 * return the background values of density and velocity at those coordinates.
 *
 * r,theta,phi: spherical coordinates
 * beta: rotation angle
 * rho,vr,vtheta,vphi: references to the background values you're setting
 */
void GetDenVelTilted(Real r, Real theta, Real phi, Real beta, Real &den,
		Real &vr, Real &vtheta, Real &vphi) {
  //Real rad(0.0), Phi(0.0), z(0.0);
  Real x, y, z;
  Real r_, theta_, phi_; // spherical coords of rotated position vector
  Real rad_, Phi_, z_; // cylindrical coords in rotated frame
  Real vK, vR; // Keplerian and (cylindrical) radial velocity components
  Real vx, vy, vz;

  // calculate values at an angle beta "below" your position
  // first, get spherical coordinates at that new position
  SphToCart(r, theta, phi, x, y, z);
  RotateAroundY(x, y, z, -beta);
  CartToSph(x, y, z, r_, theta_, phi_);
  // second, compute steady-state den+vel in the rotated frame
  SphToCyl(r_, theta_, phi_, rad_, Phi_, z_);
  den = DenProfileCyl(rad_, Phi_, z_);
  vK = VelProfileCyl(rad_, Phi_, z_);
  vR = VRProfileCyl(rad_, Phi_, z_);
  // assume R~r
  //den = DenProfileCyl(r_,phi_,z);
  //vel = VelProfileCyl(r_,phi_,z);

  // compute the velocity vector in rotated frame
  // (\vec{v} = vR*Rhat + vphi*phihat)
  vx = vR*cos(phi_) - vK*sin(phi_);
  vy = vR*sin(phi_) + vK*cos(phi_);
  vz = 0;
  // get velocity at (r,theta,phi) in the de-rotated frame
  RotateAroundY(vx, vy, vz, beta);
  VelCartToSph(theta, phi, vx, vy, vz, vr, vtheta, vphi);

  // debugging
  //printf("r,theta,phi=%.2f, %.2f, %.2f, \n", r,theta,phi);
  //printf("vel,vphi=%.2f, %.2f, \n", vel,vphi);
  //printf("vr,vtheta=%.2f, %.2f, \n", vr,vtheta);
  //printf("vx,vy=%.2f, %.2f, \n", vx,vy);

  return;
}

/**
 * Given a set of spherical coordinates and a rotation angle `beta`,
 * return the m=0 (ie, accretion) component of v_r at those coordinates.
 * (This function is used in the outer boundary condition, where it is 
 * necessary to separate the m=0 and m=1 components of v_r).
 *
 * r,theta,phi: spherical coordinates
 * beta: rotation angle
 * vr: reference to the background vr you're setting
 */
void GetVr0Tilted(Real r, Real theta, Real phi, Real beta, Real &vr) {
  Real x, y, z; // Cart. coords.
  Real r_, theta_, phi_; // spherical coords of rotated position vector
  Real rad_, Phi_, z_; // cylindrical coords in rotated frame
  Real vK, vR; // Keplerian and (cylindrical) radial velocity components
  Real vx, vy, vz;
  Real vtheta, vphi; // placeholder variables

  /* Calculate values in the disk frame. Since tilting (x_,y_,z_) by beta
   gets you to (x,y,z), tilt by -beta to go from sim to disk frame 
   quantities. */
  // first, get spherical coordinates at that new position
  SphToCart(r, theta, phi, x, y, z);
  RotateAroundY(x, y, z, -beta);
  CartToSph(x, y, z, r_, theta_, phi_);
  // second, compute steady-state den+vel in the disk/rotated frame
  SphToCyl(r_, theta_, phi_, rad_, Phi_, z_);
  vK = VelProfileCyl(rad_, Phi_, z_);
  vR = VRProfileCyl(rad_, Phi_, z_);
  // assume R~r
  //den = DenProfileCyl(r_,phi_,z);
  //vel = VelProfileCyl(r_,phi_,z);

  /* compute the velocity vector in rotated frame
     (\vec{v} = vR*Rhat + vphi*phihat) */
  vx = vR*cos(phi_) - vK*sin(phi_);
  vy = vR*sin(phi_) + vK*cos(phi_);
  vz = 0;
  // get velocity at (r,theta,phi) in the sim/de-rotated frame
  RotateAroundY(vx, vy, vz, beta);
  VelCartToSph(theta, phi, vx, vy, vz, vr, vtheta, vphi);

  return;
}

/**
 * Calculate the m=1 spherical vel components in the ghost cells.
 * W is the tilt at the boundary (TODO: implement support for twist)
*/ 
void GetVgh1Tilted(Real r_gh, Real r_ac, Real theta, Real phi,
    Real W, Real vr_ac, Real vtheta_ac, Real vphi_ac,
    Real &vr_gh1, Real &vtheta_gh1, Real &vphi_gh1) { 

    // active-cell rho and v in i=W equilibrium
    Real den_eq, vr_eq, vth_eq, vph_eq; 
    // v's deviations from equilibrium
    Real dvr, dvtheta, dvphi;
    Real vx, vy, vz;
    Real x, y, z;
    Real r_, theta_, phi_;

    // calculate v - v_0 in sim frame
    GetDenVelTilted(r_ac, theta, phi, W, den_eq, vr_eq, vth_eq, vph_eq);
    VelSphToCart(theta, phi, vr_ac - vr_eq, vtheta_ac - vth_eq, vphi_ac - vph_eq,
               vx, vy, vz);

    /* Calculate values in the disk frame. Since tilting (x_,y_,z_) [disk frame]
     * by beta gets you to (x,y,z) [sim frame], tilt by -beta to go from sim to 
     * disk frame quantities. */
    // first, get spherical coordinates at that new position
    SphToCart(r_ac, theta, phi, x, y, z);
    RotateAroundY(x, y, z, -W);
    CartToSph(x, y, z, r_, theta_, phi_);
    // calculate velocity deviations in the disk frame
    RotateAroundY(vx, vy, vz, -W);
    VelCartToSph(theta_, phi_, vx, vy, vz, dvr, dvtheta, dvphi);

    /* m=1 v_i components in the disk frame */
    dvr *= std::pow(r_gh/r_ac, -1); 
    dvtheta *= 0.; // std::pow(r_gh/r_ac, -1);  
    dvphi *= std::pow(r_gh/r_ac, -1);
    /* Rotate to sim frame */
    VelSphToCart(theta_, phi_, dvr, dvtheta, dvphi, vx, vy, vz);
    RotateAroundY(vx, vy, vz, W);
    VelCartToSph(theta, phi, vx, vy, vz, vr_gh1, vtheta_gh1, vphi_gh1);
}

/** 
 * Given a point in spherical coordinates (r,theta,phi) and the local angular 
 * momentum vector (L), calculate the point's distance from the midplane (z_mp).
 */
void GetZfromL(Real r, Real theta, Real phi, Real L[], Real &z_mp) {

  Real x, y, z;
  Real Lmag;

  // magnitude of L
  Lmag = std::sqrt(L[0]*L[0] + L[1]*L[1] + L[2]*L[2]);

  // get Cartesian coordinates
  SphToCart(r, theta, phi, x, y, z);

  // z_mp is the dot product of Lhat with the position vector
  z_mp = L[0]*x + L[1]*y + L[2]*z;
  z_mp /= Lmag;

  // debugging: for W_out=0, this is the correct z_mp 
  // z_mp = z;

  return;
}

} // namespace for custom helper functions


namespace {
//----------------------------------------------------------------------------------------
//! transform to cylindrical coordinate

void GetCylCoord(Coordinates *pco,Real &rad,Real &phi,Real &z,int i,int j,int k) {
  if (std::strcmp(COORDINATE_SYSTEM, "cylindrical") == 0) {
    rad=pco->x1v(i);
    phi=pco->x2v(j);
    z=pco->x3v(k);
  } else if (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") == 0) {
    rad=std::abs(pco->x1v(i)*std::sin(pco->x2v(j)));
    phi=pco->x3v(k);
    z=pco->x1v(i)*std::cos(pco->x2v(j));
  }
  return;
}

//----------------------------------------------------------------------------------------
//! background state helpers: gap shape
//
Real gapProfile(const Real rad, const Real phi) {
    Real r_polar = rad;
    // Jiaru's gap profile
    Real gap_func = std::tanh((r_polar-r_gap_a)/del_a) - std::tanh((r_polar-r_gap_b)/del_b);
    return 1 + 0.5*(depth_gap - 1.0) * gap_func;
    
    // Real exponent = -std::pow((r_polar - R_gap), 2) / (2 * std::pow(Delta_gap, 2));
    // return 1 + (depth_gap - 1) * std::exp(exponent);
}

//----------------------------------------------------------------------------------------
//! computes density in cylindrical coordinates

Real DenProfileCyl(const Real rad, const Real phi, const Real z) {
  Real den;
  Real p_over_r = p0_over_r0;
  //Real gap_R = gapProfile(rad,phi,z);

  if (NON_BAROTROPIC_EOS) p_over_r = PoverR(rad, phi, z);
  
  Real denmid = rho0*std::pow(rad/r0,dslope);
  Real dentem = denmid*std::exp(gm0/p_over_r*(1./std::sqrt(SQR(rad)+SQR(z))-1./rad));
  den = dentem; // * (1.0/gap_R);

  return std::max(den,dfloor);
}

//----------------------------------------------------------------------------------------
//! computes pressure/density in cylindrical coordinates

Real PoverR(const Real rad, const Real phi, const Real z) {
  Real poverr;
  poverr = p0_over_r0*std::pow(rad/r0, pslope);
  return poverr;
}

// computes gap profile
// Load gap profile from file
void Load_gap_Table(const std::string& fname) {
  std::ifstream file(fname);
  if (!file.is_open()) {
    std::cerr << "Failed to open gap table file: " << fname << std::endl;
    std::exit(EXIT_FAILURE);
  }
  Real r, gap_Prof;
  while (file >> r >> gap_Prof) {
    gap_table_r.push_back(r);
    gap_table_val.push_back(1. / gap_Prof);
  }
  file.close();
}

// Linear interpolation for gap profile
Real gap_from_Table(Real r) {
  int n = gap_table_r.size();
  if (r <= gap_table_r.front()) return gap_table_val.front();
  if (r >= gap_table_r.back())  return gap_table_val.back();

  for (int i = 0; i < n - 1; ++i) {
    if (r >= gap_table_r[i] && r <= gap_table_r[i + 1]) {
      Real r1 = gap_table_r[i], r2 = gap_table_r[i + 1];
      Real gap1 = gap_table_val[i], gap2 = gap_table_val[i + 1];
      return gap1 + (gap2 - gap1) * (r - r1) / (r2 - r1);
    }
  }
  return gap_table_val.back(); // should not reach here
}

//----------------------------------------------------------------------------------------
//! computes rotational velocity in cylindrical coordinates

Real VelProfileCyl(const Real rad, const Real phi, const Real z) {
  Real p_over_r = PoverR(rad, phi, z);
  // warning: if dslope isn't -1.5, the below line won't be correct for
  // steady-state
  Real vel = (dslope+pslope)*p_over_r/(gm0/rad) + (1.0+pslope)
             - pslope*rad/std::sqrt(rad*rad+z*z);
  vel = std::sqrt(gm0/rad)*std::sqrt(vel) - rad*Omega0;
  return vel;
}
} // namespace (for provided Athena++ functions)

//----------------------------------------------------------------------------------------
//! User-defined boundary Conditions: sets solution in ghost zones to initial values

void DiskInnerX1(MeshBlock *pmb,Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt,
                 int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  Real rad(0.0), phi(0.0), z(0.0); // cylindrical coordinates at active cell (in disk's frame)
  Real vel;
  Real rad_gh, z_gh; // cylindrical radius and height at ghost cell
  Real r_ac, r_gh; // radial coords of active and ghost cells
  Real z_ac; // cylindrical height at active cell
  Real r, theta; // polar coordinates
  Real den_gh, vr, vtheta, vphi; // background den, vel at ghost cell (spherical case)
  Real Sig0_scaled, rho0_scaled; // used to calcluate rho
  Real tau; // local damping timescale for wave-killing
  OrbitalVelocityFunc &vK = pmb->porb->OrbitalVelocity;

  // printf("ngh= %1d \n", ngh);

  if (std::strcmp(COORDINATE_SYSTEM, "cylindrical") == 0) {
    for (int k=kl; k<=ku; ++k) {
      for (int j=jl; j<=ju; ++j) {
        for (int i=1; i<=ngh; ++i) {
          GetCylCoord(pco,rad_gh,phi,z,il-i,j,k);
	  GetCylCoord(pco,rad,phi,z,il,j,k);
          prim(IDN,k,j,il-i) = prim(IDN,k,j,il) * std::pow(rad_gh/rad,-1.5);
          vel = VelProfileCyl(rad,phi,z); // not used
          if (pmb->porb->orbital_advection_defined)
            vel -= vK(pmb->porb, pco->x1v(il-i), pco->x2v(j), pco->x3v(k));
          prim(IM1,k,j,il-i) = prim(IM1,k,j,il) * std::pow(rad_gh/rad,0.5);
	  // below line excludes pressure correction to v_phi
	  prim(IM2,k,j,il-i) = prim(IM2,k,j,il) * std::pow(rad_gh/rad,-0.5);
          prim(IM3,k,j,il-i) = 0.0;
          if (NON_BAROTROPIC_EOS)
            prim(IEN,k,j,il-i) = PoverR(rad, phi, z)*prim(IDN,k,j,il-i);
        }
      }
    }
  } else if (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") == 0) {
    r_ac = pco->x1v(il);
    
    if (fix_W_in) {
      L_in[0] = -std::sin(W_in);
      L_in[1] = 0.0;
      L_in[2] = std::cos(W_in);
    }
    W_in = std::atan2(-L_in[0], L_in[2]); // arctan(-L_x/L_z)

    for (int k=kl; k<=ku; ++k) {
        phi = pco->x3v(k);
    	for (int j=jl; j<=ju; ++j) {
      		theta = pco->x2v(j);
		// set ghost cell values
		for (int i=1; i<=ngh; ++i) {
            r_gh = pco->x1v(il-i);
	 
            GetZfromL(r_gh, theta, phi, L_in, z_gh); 
            if (extrap_BCs) {
                Real vr_, vtheta_, vphi_;
                Real vx, vy, vz; 
                Real x,y,z,x_,y_,z_; // sim and disk frame Cart. coords.
                Real r_, theta_, phi_; // angular coordinates in disk frame 

                GetZfromL(r_ac, theta, phi, L_in, z_ac);

                // get extrapolated values of velocity components
                vr = prim(IM1,k,j,il);
                vtheta = prim(IM2,k,j,il);
                vphi = prim(IM3,k,j,il);
                VelSphToCart(theta, phi, vr, vtheta, vphi, vx, vy, vz);
                // rotate active velocity vector into disk frame
                RotateAroundY(vx, vy, vz, -W_in);
                // get sph. coords. in disk frame
                SphToCart(r_ac, theta, phi, x, y, z);
                RotateAroundY(x, y, z, -W_in);
                CartToSph(x, y, z, r_, theta_, phi_);
                // calculate active velocity vector in sph. coords.
                VelCartToSph(theta_, phi_, vx, vy, vz, vr_, vtheta_, vphi_);

				// extrapolate ghost cell values in midplane frame
				vr_ *= std::pow(r_gh/r_ac,-0.5);
				vtheta_ *= std::pow(r_gh/r_ac,-0.5);
				vphi_ *= std::pow(r_gh/r_ac,-0.5);

				// rotate ghost velocity vector to sim frame
                VelSphToCart(theta_, phi_, vr_, vtheta_, vphi_, vx, vy, vz);
				RotateAroundY(vx, vy, vz, W_in);
				VelCartToSph(theta, phi, vx, vy, vz, vr_, vtheta_, vphi_);  
	  		
				if (run_jiaru_type) {
					// hold density to a fixed value
					// (we can change the vr, vtheta, and vphi variables bc they aren't needed anymore)
					GetDenVelTilted(r_gh, theta, phi, W_in, den_gh, vr, vtheta, vphi);
					prim(IDN,k,j,il-i) = den_gh;
				}
				else {
					prim(IDN,k,j,il-i) = prim(IDN,k,j,il) * // den_gh;
					    DenProfileCyl(r_gh,phi,z_gh)/DenProfileCyl(r_ac,phi,z_ac); // assume r~R
				}

				prim(IM1,k,j,il-i) = vr_;
				prim(IM2,k,j,il-i) = vtheta_;
				prim(IM3,k,j,il-i) = vphi_;
			} // end extrap_BCs if block
			else { // analytic-based BCs	  
				Real vr_ac, vtheta_ac, vphi_ac;
                // m=0 components of ghost-cell v
                Real vr0, vtheta0, vphi0;
                // m=1 components of ghost-cell v
                Real vr_gh1, vtheta_gh1, vphi_gh1;
                
                vr_ac = prim(IM1,k,j,il);
                vtheta_ac = prim(IM2,k,j,il);
                vphi_ac = prim(IM3,k,j,il);
               
                // below, vi0 is only the m=0 component of vi_gh
                GetDenVelTilted(r_gh, theta, phi, W_in, den_gh, vr0, vtheta0, vphi0);
                // Use Sigma(r_ac) to set rho(r_gh) analytically; due to
                // mass pile-up in the outer disk and other effects, the inner
                // disk's rho profile will be scaled to a "rho0" that can differ
                // from the input file's rho0
                // rho_0 = Sigma_0 / (cs * sqrt(2pi))
                
				Sig0_scaled = Sigma_in * std::pow(r0 / r_ac, -1.5);
                rho0_scaled = Sig0_scaled / (std::sqrt(p0_over_r0) * std::sqrt(2*M_PI));
                // edge case: on first timestep, Sigma_in=0, so
                // just use the input file's rho0 initially
                if (rho0_scaled == 0.0) {
                   rho0_scaled = rho0;
                }
				// den_gh is scaled to the input file's rho0
				prim(IDN,k,j,il-i) = (rho0_scaled/rho0) * den_gh;

				// vel = VelProfileCyl(rad,phi,z);
				if (pmb->porb->orbital_advection_defined)
					vel -= vK(pmb->porb, pco->x1v(il-i), pco->x2v(j), pco->x3v(k));
			
                GetVgh1Tilted(r_gh, r_ac, theta, phi, W_in, 
                    vr_ac, vtheta_ac, vphi_ac,
                    vr_gh1, vtheta_gh1, vphi_gh1);
                // G=constant inner BC 
                prim(IM1,k,j,il-i) = vr0 + vr_gh1;
                prim(IM2,k,j,il-i) = vtheta0 + vtheta_gh1; // 0.0; // v_theta
                prim(IM3,k,j,il-i) = vphi0 + vphi_gh1;

            } // end analytic BCs else block
        if (NON_BAROTROPIC_EOS)
			prim(IEN,k,j,il-i) = PoverR(rad, phi, z)*prim(IDN,k,j,il-i);
        } // end i loop
      } // end k/phi loop
    } // end j/theta loop
  } // end "else if spherical_polar" block
}

//----------------------------------------------------------------------------------------
//! User-defined boundary Conditions: sets solution in ghost zones to initial values

void DiskOuterX1(MeshBlock *pmb,Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt,
                 int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  Real rad(0.0), phi(0.0), z(0.0); // cyl. coords at active cell (in disk frame)
  Real rad_gh, z_gh; // cylindrical R and z at ghost cell (in disk frame)
  Real rad_ac, z_ac;
  Real r_ac, r_gh; // spherical radii of last active and ghost cells, respectively
  Real r, theta; // polar coordinates
  Real den, vel;
  Real den_gh, vr, vtheta, vphi; // used in spherical case
  Real vr_, vtheta_, vphi_; // velocity spherical components in disk/midplane frame
  Real vx, vy, vz; // (Cartesian) ghost velocity
  Real vK_gh; // Keplerian velocity in ghost cell
  Real vr_ac0, vr_ac1; // m=0 and m=1 components of the active-cell v_r
  Real vr_gh1; // m=1 component of the ghost-cell v_r
  Real tau; // local damping timescale for wave-killing
  OrbitalVelocityFunc &vK = pmb->porb->OrbitalVelocity;
  if (std::strcmp(COORDINATE_SYSTEM, "cylindrical") == 0) {
    for (int k=kl; k<=ku; ++k) {
      for (int j=jl; j<=ju; ++j) {
        for (int i=1; i<=ngh; ++i) {
          GetCylCoord(pco,rad_gh,phi,z,iu+i,j,k);
	  GetCylCoord(pco,rad,phi,z,iu,j,k);

	  den = DenProfileCyl(rad_gh,phi,z); // slightly incorrect if dslope != -1.5
	  den = std::max(den,dfloor);
	  prim(IDN,k,j,iu+i) = den; // hold fixed at steady-state Sigma value
          //prim(IDN,k,j,iu+i) = prim(IDN,k,j,iu) * std::pow(rad_gh/rad,-1.5);

          vel = VelProfileCyl(rad,phi,z); // ignore since no orbital advection
	  if (pmb->porb->orbital_advection_defined)
            vel -= vK(pmb->porb, pco->x1v(iu+i), pco->x2v(j), pco->x3v(k));
          //prim(IM1,k,j,iu+i) = prim(IM1,k,j,iu) * std::pow(rad_gh/rad,0.5);
	  vK_gh = std::sqrt(gm0/rad_gh);
	  prim(IM1,k,j,iu+i) = -1.5*alpha_const*p0_over_r0/vK_gh; // hold fixed
	  prim(IM2,k,j,iu+i) = VelProfileCyl(rad_gh,phi,z); // slightly incorrect if dslope!=-1.5
	  prim(IM3,k,j,iu+i) = 0.0;
          if (NON_BAROTROPIC_EOS)
            prim(IEN,k,j,iu+i) = PoverR(rad, phi, z)*prim(IDN,k,j,iu+i);
        }
      }
    }
  } else if (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") == 0) {
    for (int k=kl; k<=ku; ++k) {
      phi = pco->x3v(k);
      for (int j=jl; j<=ju; ++j) {
        theta = pco->x2v(j);

        Real vr_ac, vtheta_ac, vphi_ac;
        vr_ac = prim(IM1,k,j,iu);
        vtheta_ac = prim(IM2,k,j,iu);
        vphi_ac = prim(IM3,k,j,iu);
        // set ghost cell values
        for (int i=1; i<=ngh; ++i) {
          // m=0 components of ghost-cell v
          Real vr0, vtheta0, vphi0;
          // m=1 components of ghost-cell v
          Real vr_gh1, vtheta_gh1, vphi_gh1;

          r_ac = pco->x1v(iu); 
          r_gh = pco->x1v(iu+i);

          /* get ghost zone density  */
          // below, vr is only the m=0 component of vr_gh
          GetDenVelTilted(r_gh, theta, phi, W_out, den_gh, vr0, vtheta0, vphi0);
          prim(IDN,k,j,iu+i) = den_gh; // DenProfileCyl(rad_gh,phi,z_gh); //  hold the outer rho fixed
	     
          /* Claude's suggestion
          // keep the active cell's vertical structure: scale rho(r_ac, theta) by the
          // analytic radial change, so rho*v_r is continuous row by row
          Real den_eq_ac, vr_tmp, vth_tmp, vph_tmp;
          GetDenVelTilted(r_ac, theta, phi, W_out, den_eq_ac, vr_tmp, vth_tmp, vph_tmp);
          prim(IDN,k,j,iu+i) = std::max(prim(IDN,k,j,iu) * den_gh/den_eq_ac, dfloor);
          */

          GetVgh1Tilted(r_gh, r_ac, theta, phi, W_out, 
                vr_ac, vtheta_ac, vphi_ac,
                vr_gh1, vtheta_gh1, vphi_gh1);
          
          prim(IM1,k,j,iu+i) = vr0 + vr_gh1;
          prim(IM2,k,j,iu+i) = vtheta0 + vtheta_gh1; // 0.0; // v_theta
          prim(IM3,k,j,iu+i) = vphi0 + vphi_gh1; // VelProfileCyl(rad_gh,phi,z_gh); // v_phi
          

          /* // simple extrapolation
          prim(IM1,k,j,iu+i) = prim(IM1,k,j,iu) * std::pow(r_gh/r_ac, -1); 
          prim(IM2,k,j,iu+i) = prim(IM2,k,j,iu) * std::pow(r_gh/r_ac, -1);  
          prim(IM3,k,j,iu+i) = prim(IM3,k,j,iu) * std::pow(r_gh/r_ac, -1);
          */
          /* 
           * // get ghost zone vr
          GetVr0Tilted(r_ac, theta, phi, W_out, vr_ac0);
          vr_ac1 = prim(IM1,k,j,iu) - vr_ac0;
          vr_gh1 = vr_ac1 * std::pow(rad_gh/rad_ac, -1);
          // add m=0 and m=1 components of vr_gh
          prim(IM1,k,j,iu+i) = vr + vr_gh1;
          
          // get ghost zone vphi
          Real vphi_ac, vphi_gh;
          vphi_ac = prim(IM3,k,j,iu);
          GetVphiOutTilted(rad_gh, rad_ac, theta, phi, W_out, vphi_ac, vphi_gh);
          prim(IM3,k,j,iu+i) = vphi_gh;
          */

          if (pmb->porb->orbital_advection_defined)
            vel -= vK(pmb->porb, pco->x1v(iu+i), pco->x2v(j), pco->x3v(k));
	  
          if (NON_BAROTROPIC_EOS)
            prim(IEN,k,j,iu+i) = PoverR(rad, phi, z)*prim(IDN,k,j,iu+i);
        } // end i loop
      } // end j loop 
    } // end k loop
  } // end spherical_polar block
}

//----------------------------------------------------------------------------------------
//! User-defined boundary Conditions: sets solution in ghost zones to initial values

void DiskInnerX2(MeshBlock *pmb,Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt,
                 int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  Real rad(0.0), phi(0.0), z(0.0);
  Real vel;
  OrbitalVelocityFunc &vK = pmb->porb->OrbitalVelocity;
  if (std::strcmp(COORDINATE_SYSTEM, "cylindrical") == 0) {
    for (int k=kl; k<=ku; ++k) {
      for (int j=1; j<=ngh; ++j) {
        for (int i=il; i<=iu; ++i) {
          GetCylCoord(pco,rad,phi,z,i,jl-j,k);
          prim(IDN,k,jl-j,i) = DenProfileCyl(rad,phi,z);
          vel = VelProfileCyl(rad,phi,z);
          if (pmb->porb->orbital_advection_defined)
            vel -= vK(pmb->porb, pco->x1v(i), pco->x2v(jl-j), pco->x3v(k));
          prim(IM1,k,jl-j,i) = 0.0;
          prim(IM2,k,jl-j,i) = vel;
          prim(IM3,k,jl-j,i) = 0.0;
          if (NON_BAROTROPIC_EOS)
            prim(IEN,k,jl-j,i) = PoverR(rad, phi, z)*prim(IDN,k,jl-j,i);
        }
      }
    }
  } else if (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") == 0) {
    for (int k=kl; k<=ku; ++k) {
      for (int j=1; j<=ngh; ++j) {
        for (int i=il; i<=iu; ++i) {
          GetCylCoord(pco,rad,phi,z,i,jl-j,k);
          prim(IDN,k,jl-j,i) = DenProfileCyl(rad,phi,z);
          vel = VelProfileCyl(rad,phi,z);
          if (pmb->porb->orbital_advection_defined)
            vel -= vK(pmb->porb, pco->x1v(i), pco->x2v(jl-j), pco->x3v(k));
          prim(IM1,k,jl-j,i) = 0.0;
          prim(IM2,k,jl-j,i) = 0.0;
          prim(IM3,k,jl-j,i) = vel;
          if (NON_BAROTROPIC_EOS)
            prim(IEN,k,jl-j,i) = PoverR(rad, phi, z)*prim(IDN,k,jl-j,i);
        }
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! User-defined boundary Conditions: sets solution in ghost zones to initial values

void DiskOuterX2(MeshBlock *pmb,Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt,
                 int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  Real rad(0.0), phi(0.0), z(0.0);
  Real vel;
  OrbitalVelocityFunc &vK = pmb->porb->OrbitalVelocity;
  if (std::strcmp(COORDINATE_SYSTEM, "cylindrical") == 0) {
    for (int k=kl; k<=ku; ++k) {
      for (int j=1; j<=ngh; ++j) {
        for (int i=il; i<=iu; ++i) {
          GetCylCoord(pco,rad,phi,z,i,ju+j,k);
          prim(IDN,k,ju+j,i) = DenProfileCyl(rad,phi,z);
          vel = VelProfileCyl(rad,phi,z);
          if (pmb->porb->orbital_advection_defined)
            vel -= vK(pmb->porb, pco->x1v(i), pco->x2v(ju+j), pco->x3v(k));
          prim(IM1,k,ju+j,i) = 0.0;
          prim(IM2,k,ju+j,i) = vel;
          prim(IM3,k,ju+j,i) = 0.0;
          if (NON_BAROTROPIC_EOS)
            prim(IEN,k,ju+j,i) = PoverR(rad, phi, z)*prim(IDN,k,ju+j,i);
        }
      }
    }
  } else if (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") == 0) {
    for (int k=kl; k<=ku; ++k) {
      for (int j=1; j<=ngh; ++j) {
        for (int i=il; i<=iu; ++i) {
          GetCylCoord(pco,rad,phi,z,i,ju+j,k);
          prim(IDN,k,ju+j,i) = DenProfileCyl(rad,phi,z);
          vel = VelProfileCyl(rad,phi,z);
          if (pmb->porb->orbital_advection_defined)
            vel -= vK(pmb->porb, pco->x1v(i), pco->x2v(ju+j), pco->x3v(k));
          prim(IM1,k,ju+j,i) = 0.0;
          prim(IM2,k,ju+j,i) = 0.0;
          prim(IM3,k,ju+j,i) = vel;
          if (NON_BAROTROPIC_EOS)
            prim(IEN,k,ju+j,i) = PoverR(rad, phi, z)*prim(IDN,k,ju+j,i);
        }
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! User-defined boundary Conditions: sets solution in ghost zones to initial values

void DiskInnerX3(MeshBlock *pmb,Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt,
                 int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  Real rad(0.0), phi(0.0), z(0.0);
  Real vel;
  OrbitalVelocityFunc &vK = pmb->porb->OrbitalVelocity;
  if (std::strcmp(COORDINATE_SYSTEM, "cylindrical") == 0) {
    for (int k=1; k<=ngh; ++k) {
      for (int j=jl; j<=ju; ++j) {
        for (int i=il; i<=iu; ++i) {
          GetCylCoord(pco,rad,phi,z,i,j,kl-k);
          prim(IDN,kl-k,j,i) = DenProfileCyl(rad,phi,z);
          vel = VelProfileCyl(rad,phi,z);
          if (pmb->porb->orbital_advection_defined)
            vel -= vK(pmb->porb, pco->x1v(i), pco->x2v(j), pco->x3v(kl-k));
          prim(IM1,kl-k,j,i) = 0.0;
          prim(IM2,kl-k,j,i) = vel;
          prim(IM3,kl-k,j,i) = 0.0;
          if (NON_BAROTROPIC_EOS)
            prim(IEN,kl-k,j,i) = PoverR(rad, phi, z)*prim(IDN,kl-k,j,i);
        }
      }
    }
  } else if (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") == 0) {
    for (int k=1; k<=ngh; ++k) {
      for (int j=jl; j<=ju; ++j) {
        for (int i=il; i<=iu; ++i) {
          GetCylCoord(pco,rad,phi,z,i,j,kl-k);
          prim(IDN,kl-k,j,i) = DenProfileCyl(rad,phi,z);
          vel = VelProfileCyl(rad,phi,z);
          if (pmb->porb->orbital_advection_defined)
            vel -= vK(pmb->porb, pco->x1v(i), pco->x2v(j), pco->x3v(kl-k));
          prim(IM1,kl-k,j,i) = 0.0;
          prim(IM2,kl-k,j,i) = 0.0;
          prim(IM3,kl-k,j,i) = vel;
          if (NON_BAROTROPIC_EOS)
            prim(IEN,kl-k,j,i) = PoverR(rad, phi, z)*prim(IDN,kl-k,j,i);
        }
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! User-defined boundary Conditions: sets solution in ghost zones to initial values

void DiskOuterX3(MeshBlock *pmb,Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                 Real time, Real dt,
                 int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  Real rad(0.0), phi(0.0), z(0.0);
  Real vel;
  OrbitalVelocityFunc &vK = pmb->porb->OrbitalVelocity;
  if (std::strcmp(COORDINATE_SYSTEM, "cylindrical") == 0) {
    for (int k=1; k<=ngh; ++k) {
      for (int j=jl; j<=ju; ++j) {
        for (int i=il; i<=iu; ++i) {
          GetCylCoord(pco,rad,phi,z,i,j,ku+k);
          prim(IDN,ku+k,j,i) = DenProfileCyl(rad,phi,z);
          vel = VelProfileCyl(rad,phi,z);
          if (pmb->porb->orbital_advection_defined)
            vel -= vK(pmb->porb, pco->x1v(i), pco->x2v(j), pco->x3v(ku+k));
          prim(IM1,ku+k,j,i) = 0.0;
          prim(IM2,ku+k,j,i) = vel;
          prim(IM3,ku+k,j,i) = 0.0;
          if (NON_BAROTROPIC_EOS)
            prim(IEN,ku+k,j,i) = PoverR(rad, phi, z)*prim(IDN,ku+k,j,i);
        }
      }
    }
  } else if (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") == 0) {
    for (int k=1; k<=ngh; ++k) {
      for (int j=jl; j<=ju; ++j) {
        for (int i=il; i<=iu; ++i) {
          GetCylCoord(pco,rad,phi,z,i,j,ku+k);
          prim(IDN,ku+k,j,i) = DenProfileCyl(rad,phi,z);
          vel = VelProfileCyl(rad,phi,z);
          if (pmb->porb->orbital_advection_defined)
            vel -= vK(pmb->porb, pco->x1v(i), pco->x2v(j), pco->x3v(ku+k));
          prim(IM1,ku+k,j,i) = 0.0;
          prim(IM2,ku+k,j,i) = 0.0;
          prim(IM3,ku+k,j,i) = vel;
          if (NON_BAROTROPIC_EOS)
            prim(IEN,ku+k,j,i) = PoverR(rad, phi, z)*prim(IDN,ku+k,j,i);
        }
      }
    }
  }
}
