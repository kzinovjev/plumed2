/* +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    Copyright (c) 2026 Kirill Zinovjev

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published
    by the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.

    You should have received a copy of the GNU Lesser General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.
+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++ */
#include "bias/Bias.h"
#include "core/ActionAtomistic.h"
#include "core/ActionRegister.h"
#include "core/Checkpointing.h"
#include "core/PlumedMain.h"
#include "tools/Checkpoint.h"
#include "tools/Communicator.h"
#include "tools/File.h"
#include "tools/FileTools.h"
#include "tools/Matrix.h"
#include "tools/Units.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace PLMD {
namespace asm_module {

//+PLUMEDOC BIAS ASM
/*
Optimize a minimum free-energy path in collective-variable space with the adaptive string method.

The path between two states is discretized into $N \ge 2$ nodes
$\{\mathbf{z}_i\}_{i=0}^{N-1}$ in the space of scalar CVs
$\boldsymbol{\xi}=(\xi_1,\dots,\xi_n)$ given in `ARG`, using one replica per
node. Any scalar PLUMED CVs can be used, provided every atom they depend on has
a positive mass and appears in `ATOMS`.

## Restraint

Replica $i$ is restrained to $\mathbf{z}_i$ by

$$
V_i(\mathbf{r}) = \frac{\eta(t)}{2}\,
\Delta\boldsymbol{\xi}^\top \mathbf{B}_i\,\Delta\boldsymbol{\xi}, \qquad
\Delta\boldsymbol{\xi} = \boldsymbol{\xi}(\mathbf{r}) - \mathbf{z}_i,
$$

accounting for periodicity, while $\eta(t)$ ramps from 0 to 1 over
`PREPARATION_STEPS`. The stiffness matrix combines $K_{l,i}$ (initially
`FORCE_CONSTANT_L`) along the unit tangent $\mathbf{n}_i$ with the orthogonal
constant $K_d$ (`FORCE_CONSTANT_D`), where
$\mathbf{n}_i^\top\mathbf{M}_i^{-1}\mathbf{n}_i = 1$:

$$
\mathbf{B}_i = (K_{l,i}-K_d)\,(\mathbf{M}_i^{-1}\mathbf{n}_i)
                              (\mathbf{M}_i^{-1}\mathbf{n}_i)^\top
             + K_d\,\mathbf{M}_i^{-1}.
$$

The mass-weighted metric tensor,

$$
M_{jk}(\mathbf{r}) = \sum_a \frac{1}{m_a}\,
\frac{\partial \xi_j}{\partial \mathbf{r}_a}\cdot
\frac{\partial \xi_k}{\partial \mathbf{r}_a},
$$

is updated every step by an exponential moving average with weight `MAV_DAMP`.
Distances use $\mathbf{M}^{-1}$ in units of $\text{length}\cdot\sqrt{\text{mass}}$,
allowing different CVs to be combined.

## String evolution

Without `GUESS_FILE`, the initial string comes from the replicas' first-step
CVs. Otherwise, `GUESS_FILE` starts with the number of points, followed by the
CV values of each point. Any number from 2 onward is allowed. If it differs
from the number of replicas, the nodes are placed at equal distances along the
line through the points.

From production step `START_STEP`, each replica accumulates:

$$
\begin{aligned}
\delta\mathbf{z} &= K_d\,(\Delta\boldsymbol{\xi} - t\,\mathbf{n}_i), \qquad
t = \Delta\boldsymbol{\xi}^\top \mathbf{M}_i^{-1}\mathbf{n}_i, \\
\delta p &= K_{l,i}\,x, \qquad x = p_i^0 - p_i - t, \\
\delta K &= \frac{k_B T}{(\Delta/2)^2} - \frac{k_B T}{\langle x^2\rangle}
            + \kappa\,\langle x\rangle^2,
\end{aligned}
$$

where $p_i$ is the node position along the string of length $L$,
$\Delta = L/(N-1)$, $p_i^0 = i\Delta$, and $\kappa$ is `FORCE_KAPPA`. Every
`PACE` steps, averaged drifts are integrated over one time step via
$\dot{\mathbf{z}}=\delta\mathbf{z}/\gamma$ (`GAMMA`),
$\dot{p}=\delta p/\gamma_p$ (`POSITION_GAMMA`), and $\dot{K}_l=\delta K/\tau$
(`FORCE_TAU`). The ends stay fixed unless `FREE_ENDS` is set, and $K_{l,i}$
rescales by $(L_{\text{old}}/L_{\text{new}})^2$ unless `NO_RESCALE_FORCES` is
set. Interior nodes are then reparameterized, and tangents use a least-squares
cubic spline for $N \ge 4$ or finite differences for $N < 4$.

Three properties guide parameter choice. Increasing `PACE` slows evolution by
the same factor relative to `PACE=1`. The metric memory (`1/MAV_DAMP`
steps) and the 100-step memory of $\langle x\rangle$ and $\langle x^2\rangle$
(after which $\delta K$ starts) count MD steps, not physical time. $K_{l,i}$ is
not allowed below zero, where it would push the replica away from its node. At
zero the replica moves freely along the string until $\delta K$ becomes
positive. If this happens often, increase `FORCE_TAU` or the number of nodes.

## Replicas

All $N$ replicas must have the same `ASM` input, and each keeps its node. The
MD code handles replica exchange by swapping coordinates while biases stay on
their replicas. Bias evaluations for an exchange leave the string unchanged.

## Output and convergence

Outputs go to `DIR` or the current directory. `GUESS_FILE` and `STATE_RFILE`
are relative to the working directory and ignore `DIR` (e.g.
`STATE_RFILE=out/1000.ck`). Production step `STEP` starts at 1, while 0 is the
initial string. Each replica appends its CVs to `NODE.dat` (numbered from 1)
every production step, also with `FIXED_STRING`.

At startup, `0.string` and the first line of `node_positions.dat` and
`force_constants.dat` are written. Unless `FIXED_STRING` is set, four files are
updated every `WSTRIDE` steps:

- `STEP.string`: unwrapped node coordinates, one per line.
- `node_positions.dat`: normalized positions $p_i/L$.
- `force_constants.dat`: force constants $K_{l,i}$.
- `convergence.dat`: prior output steps and mean metric distance to the current
  string.

Convergence appears when recent distances stay small while the distance from
`0.string`, node positions, and force constants plateau. Every `STATE_WSTRIDE`
steps, also with `FIXED_STRING`, `STEP.ck` saves the full state.

## Restart

With [RESTART](RESTART.md) and `STATE_RFILE=STEP.ck`, execution resumes at
production step `STEP+1` regardless of the MD step, so starting coordinates
must match `STEP.ck`. Existing `STEP.string` files are read back so
`convergence.dat` keeps its history. Since `.dat` files are appended, restart
from the latest `.ck` file.

With [CHECKPOINT](CHECKPOINT.md), the full state is stored, also during
preparation. On restart, output files are truncated to the checkpoint step and
`STATE_RFILE` is ignored.

## Free energy

After convergence, compute the free-energy profile by umbrella sampling with
[FUNCPATHASM](FUNCPATHASM.md) and [RESTRAINT](RESTRAINT.md), following the
[FUNCPATHASM](FUNCPATHASM.md) procedure.

## Examples

Run four replicas in two distances from their initial structures:

```plumed
#SETTINGS NREPLICAS=4
d1: DISTANCE ATOMS=1,2
d2: DISTANCE ATOMS=3,4
asm: ASM ARG=d1,d2 ATOMS=1-4 WSTRIDE=500 TEMP=300
PRINT ARG=asm.bias,asm.force2 FILE=colvar STRIDE=10
```

Restart that run from production step 1000:

```plumed
#SETTINGS NREPLICAS=4
RESTART
d1: DISTANCE ATOMS=1,2
d2: DISTANCE ATOMS=3,4
asm: ASM ARG=d1,d2 ATOMS=1-4 WSTRIDE=500 TEMP=300 STATE_RFILE=1000.ck
```

Read a three-point string and interpolate it onto four replicas:

```plumed
#SETTINGS NREPLICAS=4 INPUTFILES=extras/asm_guess.dat
d1: DISTANCE ATOMS=1,2
d2: DISTANCE ATOMS=3,4
asm: ASM ARG=d1,d2 ATOMS=1-4 GUESS_FILE=extras/asm_guess.dat TEMP=300
```

Define the signed distance of atom 1 from the plane of atoms 2, 3, and 4 using
[GHOST](GHOST.md) and [PROJECTION_ON_AXIS](PROJECTION_ON_AXIS.md). Swapping two
plane atoms flips the sign, and `ATOMS` lists real atoms:

```plumed
#SETTINGS NREPLICAS=4
d1: DISTANCE ATOMS=1,5
normal: GHOST ATOMS=2,3,4 COORDINATES=0,0.1,0
plane: PROJECTION_ON_AXIS AXIS_ATOMS=2,normal ATOM=1
asm: ASM ARG=d1,plane.proj ATOMS=1-5 TEMP=300
```

*/
//+ENDPLUMEDOC

typedef std::vector<std::vector<double>> Path;   // [point][cv]

class ASM :
  public bias::Bias,
  public ActionAtomistic {
  struct Node {
    std::vector<double> cv;
    std::vector<double> tangent;
    Matrix<double> metric;          // running average of M
    Matrix<double> inverse_metric;  // always the inverse of metric
    Matrix<double> stiffness;       // B
    double position=0.0;            // along the string
    double kappa=0.0;               // K_l
// sums of the drifts since the last move of the string
    std::vector<double> cv_drift;
    double position_drift=0.0;
    double kappa_drift=0.0;
// running averages of the distance from the target position along the string
    double mean_offset=0.0;
    double mean_offset2=0.0;
/// The whole state of a node: f(name, pointer to the data, number of elements)
    template<class F> void forEachField(F f);
  };

  unsigned ncv;
  unsigned nnodes;
  unsigned node;
  bool terminal;
  std::vector<Node> nodes;     // this replica changes only its own node, gatherNodes() updates the others
  double string_length=0.0;

  double kbt;
  double kappa_l=std::numeric_limits<double>::quiet_NaN();   // from input, NaN if not given
  double kappa_d=std::numeric_limits<double>::quiet_NaN();
  double gamma;
  double position_gamma;
  double force_tau;
  double force_kappa;
  double metric_damping;
  bool fixed_string;
  bool free_ends;
  bool no_rescale_forces;

  long long preparation_steps;
  long long start_step=0;
  long long pace;
  long long wstride;
  long long state_wstride;
// production step first_local corresponds to step engine_start of the MD code
  long long first_local=0;
  long long engine_start=-1;
  bool initialized=false;
  bool resumed=false;          // the state was read from a file
  std::string state_rfile;

  Path guess;
  std::map<AtomNumber,double> inverse_mass;

  std::string dir;
  OFile cv_file;
  OFile positions_file;
  OFile kappa_file;
  OFile convergence_file;
// strings already written, for convergence.dat (only on the replica with the first node)
  std::vector<std::pair<long long,Path>> history;

  Value* value_force2=nullptr;

  long long localStep() const;
  void initialize();
  void readGuess(const std::string& name);

  void sampleMetric(Matrix<double>& metric);
  void updateInverseMetric(unsigned i);
  void gatherNodes();
  std::vector<double> delta(const std::vector<double>& from,const std::vector<double>& to) const;
  Path continuousString() const;
  void makeContinuous(Path& path) const;
  std::vector<double> arcLengths(const Path& path) const;
  void normalizeTangent();
  void updateRestraint();
  double limitedShift(double shift) const;
  void accumulate(long long step);
  void moveString();

  void openFile(OFile& file,const std::string& name);
  void writeString(long long step);
  void writeParameters();
  void readHistory(long long last);
  void writeConvergence();
  void writeState(long long step);
  void readState();
public:
  static void registerKeywords(Keywords& keys);
  explicit ASM(const ActionOptions&);
  void calculate() override;
  void update() override;
  bool checkNeedsGradients() const override {
    return true;
  }
  bool actionHasForces() override {
    return false;
  }
  void calculateNumericalDerivatives(ActionWithValue*) override {
    error("numerical derivatives are not available");
  }
  void lockRequests() override {
    ActionAtomistic::lockRequests();
    ActionWithArguments::lockRequests();
  }
  void unlockRequests() override {
    ActionAtomistic::unlockRequests();
    ActionWithArguments::unlockRequests();
  }
  bool hasCheckpointState() const override {
    return true;
  }
  void writeCheckpoint(CheckpointWriter&) override;
  void readCheckpoint(CheckpointReader&) override;
};

PLUMED_REGISTER_ACTION(ASM,"ASM")

namespace {

double metricNorm(const std::vector<double>& v,const Matrix<double>& m) {
  std::vector<double> mv;
  mult(m,v,mv);
  return std::sqrt(std::max(0.0,dotProduct(v,mv)));
}

Matrix<double> weightedSum(double wa,const Matrix<double>& a,double wb,const Matrix<double>& b) {
  Matrix<double> sum(a.nrows(),a.ncols());
  for(unsigned i=0; i<a.nrows(); ++i) {
    for(unsigned j=0; j<a.ncols(); ++j) {
      sum(i,j)=wa*a(i,j)+wb*b(i,j);
    }
  }
  return sum;
}

/// Point of a polyline at distance s from its beginning
std::vector<double> interpolate(const Path& path,const std::vector<double>& arc,double s) {
  unsigned j=1;
  while(j+1<path.size() && arc[j]<s) {
    ++j;
  }
  const double segment=arc[j]-arc[j-1];
  const double fraction=segment>0.0 ? (s-arc[j-1])/segment : 0.0;
  std::vector<double> point(path[j]);
  for(unsigned k=0; k<point.size(); ++k) {
    point[k]=path[j-1][k]+(path[j][k]-path[j-1][k])*fraction;
  }
  return point;
}

/// Tangent at distance s along the path of the natural cubic spline with equal segments
/// that fits the points, at distances arc, with least squares
std::vector<double> splineTangent(const Path& path,const std::vector<double>& arc,double s) {
  const unsigned npoints=path.size();
  const unsigned nseg=npoints/2-1;
  const unsigned nknots=nseg+1;
  const double h=arc.back()/nseg;

  // second derivatives of the spline at the knots: sum_j second(i,j)*knot_j, zero at the ends
  Matrix<double> second(nknots,nknots);
  if(nseg>1) {
    Matrix<double> tridiagonal(nseg-1,nseg-1), difference(nseg-1,nknots), inverse, product;
    for(unsigned i=0; i<nseg-1; ++i) {
      tridiagonal(i,i)=4.0;
      if(i>0) {
        tridiagonal(i,i-1)=tridiagonal(i-1,i)=1.0;
      }
      difference(i,i)=difference(i,i+2)=6.0/(h*h);
      difference(i,i+1)=-12.0/(h*h);
    }
    Invert(tridiagonal,inverse);
    mult(inverse,difference,product);
    for(unsigned i=0; i<nseg-1; ++i) {
      for(unsigned j=0; j<nknots; ++j) {
        second(i+1,j)=product(i,j);
      }
    }
  }
  auto segment=[&](double x) {
    return std::min(nseg-1,unsigned(std::max(0.0,x/h)));
  };

  // spline(arc_i) = sum_j design(i,j)*knot_j
  Matrix<double> design(npoints,nknots);
  for(unsigned i=0; i<npoints; ++i) {
    const unsigned k=segment(arc[i]);
    const double t=arc[i]-k*h;
    for(unsigned j=0; j<nknots; ++j) {
      design(i,j)=t*t*t/(6.0*h)*(second(k+1,j)-second(k,j))
                  +0.5*t*t*second(k,j)
                  -t*h/6.0*(second(k+1,j)+2.0*second(k,j));
    }
    design(i,k)+=1.0-t/h;
    design(i,k+1)+=t/h;
  }
  // spline'(s) = sum_j derivative_j*knot_j
  const unsigned k=segment(s);
  const double t=s-k*h;
  std::vector<double> derivative(nknots);
  for(unsigned j=0; j<nknots; ++j) {
    derivative[j]=0.5*t*t/h*(second(k+1,j)-second(k,j))+t*second(k,j)-h/6.0*(second(k+1,j)+2.0*second(k,j));
  }
  derivative[k]-=1.0/h;
  derivative[k+1]+=1.0/h;

  // the knots are the solution of the normal equations, so the derivative is a weighted sum of the points
  Matrix<double> transposed, normal, inverse;
  transpose(design,transposed);
  mult(transposed,design,normal);
  Invert(normal,inverse);
  std::vector<double> solution, weights, tangent(path[0].size());
  mult(inverse,derivative,solution);
  mult(design,solution,weights);
  for(unsigned i=0; i<npoints; ++i) {
    for(unsigned j=0; j<tangent.size(); ++j) {
      tangent[j]+=weights[i]*path[i][j];
    }
  }
  return tangent;
}

/// Read a number from a text file
bool readNumber(FILE* file,double& x) {
  return std::fscanf(file,"%lg",&x)==1 && std::isfinite(x);
}

}

template<class F>
void ASM::Node::forEachField(F f) {
  f("string",cv.data(),cv.size());
  f("Mav",metric.getVector().data(),metric.getVector().size());
  f("pos",&position,1);
  f("K_l",&kappa,1);
  f("n",tangent.data(),tangent.size());
  f("B",stiffness.getVector().data(),stiffness.getVector().size());
  f("dz",cv_drift.data(),cv_drift.size());
  f("dpos",&position_drift,1);
  f("dK",&kappa_drift,1);
  f("mean_dx",&mean_offset,1);
  f("mean_sigma2",&mean_offset2,1);
}

void ASM::registerKeywords(Keywords& keys) {
  Bias::registerKeywords(keys);
  ActionAtomistic::registerKeywords(keys);
  keys.add("atoms","ATOMS","the atoms on which the CVs depend, whose masses enter the metric tensor, by default all the atoms of the MD code");
  keys.add("optional","TEMP","the system temperature, needed only if the MD code does not pass it to PLUMED");
  keys.add("optional","DIR","the existing directory where output files are written, by default the current one");
  keys.add("compulsory","WSTRIDE","100","the number of production steps between outputs of the string and diagnostics");
  keys.add("optional","STATE_WSTRIDE","the number of production steps between two files with the state needed to restart, by default WSTRIDE");
  keys.add("optional","STATE_RFILE","the file with the state to restart from, used with RESTART");
  keys.add("optional","GUESS_FILE","the plain-text file containing the initial string, by default made of the initial CVs of the replicas");
  keys.add("optional","PREPARATION_STEPS","the number of steps over which the restraint ramps linearly from zero to full strength, by default those in 1 ps");
  keys.add("optional","START_STEP","the production step at which the string starts to evolve, by default the first one");
  keys.add("compulsory","PACE","1","the number of production steps between string updates. Drifts are averaged over PACE steps and integrated over one time step");
  keys.add("optional","FORCE_CONSTANT_L","the initial force constant along the string, in energy/(mass*length^2), by default kBT divided by the square of half the initial spacing between consecutive nodes");
  keys.add("optional","FORCE_CONSTANT_D","the force constant orthogonal to the string, in energy/(mass*length^2), by default half the initial FORCE_CONSTANT_L. Setting it to 0 disables the orthogonal force and orthogonal node motion");
  keys.add("optional","GAMMA","the friction of the nodes in CV space, in inverse time, by default 2000 inverse ps");
  keys.add("optional","POSITION_GAMMA","the friction of the node positions along the string, in inverse time, by default 200000 inverse ps");
  keys.add("optional","FORCE_TAU","the relaxation time of the force constants along the string, by default 5 ps");
  keys.add("optional","FORCE_KAPPA","the coefficient that increases the force constant when a node lags from its target position, in energy/(mass*length^2)^2, by default 41840000 in PLUMED units, which is 1000 with kcal/mol and A");
  keys.add("compulsory","MAV_DAMP","1e-3","the weight of each new sample in the exponential moving average of the metric tensor, between 0 and 1");
  keys.addFlag("FIXED_STRING",false,"keep the string, metric tensors, and force constants fixed while retaining the node restraints");
  keys.addFlag("FREE_ENDS",false,"allow the first and last nodes to move orthogonally to the string");
  keys.addFlag("NO_RESCALE_FORCES",false,"do not rescale the force constants inversely with the squared length of the string");
  keys.use("RESTART");
  keys.addOutputComponent("force2","default","scalar","the instantaneous value of the squared force due to this bias potential");
  keys.addDOI("10.1021/acs.jpca.7b10842");
}

ASM::ASM(const ActionOptions& ao):
  PLUMED_BIAS_INIT(ao),
  ActionAtomistic(ao),
  ncv(getNumberOfArguments()),
  nnodes(getNumberOfReplicas()),
  node(getReplicaIndex()),
  terminal(node==0 || node+1==nnodes) {
  if(nnodes<2) {
    error("at least 2 replicas are needed, one for each node of the string");
  }
  if(getStride()!=1) {
    error("STRIDE should be 1");
  }

  std::vector<AtomNumber> atoms;
  parseAtomList("ATOMS",atoms);
  if(atoms.empty()) {
    std::vector<std::string> all(1,"@mdatoms");
    interpretAtomList(all,atoms);
  }

  parse("DIR",dir);
  if(!dir.empty() && dir.back()!='/') {
    dir+='/';
  }
  parse("STATE_RFILE",state_rfile);
  std::string guess_file;
  parse("GUESS_FILE",guess_file);

  // the defaults are given in ps, kJ/mol, nm and Da
  const Units& units=getUnits();
  const double inertia=units.getMass()*units.getLength()*units.getLength();
  const double ps=1.0/units.getTime();

  if(!(getTimeStep()>0.0)) {
    error("the time step should be positive");
  }
  preparation_steps=std::llround(ps/getTimeStep());
  parse("PREPARATION_STEPS",preparation_steps);
  parse("START_STEP",start_step);
  parse("PACE",pace);
  parse("WSTRIDE",wstride);
  state_wstride=wstride;
  parse("STATE_WSTRIDE",state_wstride);
  if(preparation_steps<0 || start_step<0) {
    error("PREPARATION_STEPS and START_STEP should not be negative");
  }
  if(pace<=0 || wstride<=0 || state_wstride<=0) {
    error("PACE, WSTRIDE and STATE_WSTRIDE should be positive");
  }

  gamma=2000.0/ps;
  parse("GAMMA",gamma);
  position_gamma=200000.0/ps;
  parse("POSITION_GAMMA",position_gamma);
  force_tau=5.0*ps;
  parse("FORCE_TAU",force_tau);
  force_kappa=4.184e7*inertia*inertia/units.getEnergy();
  parse("FORCE_KAPPA",force_kappa);
  parse("MAV_DAMP",metric_damping);
  if(!(gamma>0.0 && position_gamma>0.0 && force_tau>0.0)) {
    error("GAMMA, POSITION_GAMMA and FORCE_TAU should be positive");
  }
  if(!(force_kappa>=0.0)) {
    error("FORCE_KAPPA should not be negative");
  }
  if(!(metric_damping>=0.0 && metric_damping<=1.0)) {
    error("MAV_DAMP should be between 0 and 1");
  }

  parseFlag("FIXED_STRING",fixed_string);
  parseFlag("FREE_ENDS",free_ends);
  parseFlag("NO_RESCALE_FORCES",no_rescale_forces);

  parse("FORCE_CONSTANT_L",kappa_l);
  parse("FORCE_CONSTANT_D",kappa_d);
  if(kappa_l<=0.0) {
    error("FORCE_CONSTANT_L should be positive");
  }
  if(kappa_d<0.0) {
    error("FORCE_CONSTANT_D should not be negative");
  }

  kbt=getkBT();
  if(!(kbt>0.0)) {
    error("the temperature is not known: use TEMP");
  }

  checkRead();

  if(!guess_file.empty()) {
    readGuess(guess_file);
  }
  const bool from_checkpoint=getRestart() && plumed.checkpointing.isRestartingFromCheckpoint();
  if(getRestart() && !from_checkpoint && state_rfile.empty()) {
    error("STATE_RFILE is needed to restart without CHECKPOINT");
  }
  if(!getRestart() && !state_rfile.empty() && !plumed.parseOnlyMode()) {   // the manual only parses its examples
    error("STATE_RFILE is read only with RESTART");
  }

  addComponent("force2");
  componentIsNotPeriodic("force2");
  value_force2=getPntrToComponent("force2");

  nodes.resize(nnodes);
  for(auto& n : nodes) {
    n.cv.assign(ncv,0.0);
    n.tangent.assign(ncv,0.0);
    n.cv_drift.assign(ncv,0.0);
    n.metric.resize(ncv,ncv);
    n.inverse_metric.resize(ncv,ncv);
    n.stiffness.resize(ncv,ncv);
  }

  requestAtoms(atoms,false);

  log.printf("  string with %u nodes in the space of %u CVs, this replica owns node %u\n",nnodes,ncv,node+1);
  log.printf("  output in %s every %lld steps, state saved every %lld steps\n",dir.empty() ? "the current directory" : dir.c_str(),wstride,state_wstride);
  log.printf("  %lld preparation steps\n",preparation_steps);
  if(!fixed_string) {
    log.printf("  the string moves every %lld steps, starting from production step %lld\n",pace,start_step);
    log.printf("  frictions of the nodes %g and of their positions %g, relaxation time of the force constants %g\n",gamma,position_gamma,force_tau);
    log.printf("  force kappa %g, metric damping %g, ends %s, force constants %s with the length of the string\n",force_kappa,metric_damping,
               free_ends ? "free" : "fixed",no_rescale_forces ? "not rescaled" : "rescaled");
  } else {
    log.printf("  the string does not move\n");
  }
  log<<"  Bibliography "<<cite("Zinovjev and Tunon, J. Phys. Chem. A 121, 9764 (2017)")<<"\n";

  // from inverse time to the units of the equations of motion, energy*time/(mass*length^2)
  const double friction_units=inertia/(units.getEnergy()*units.getTime()*units.getTime());
  gamma*=friction_units;
  position_gamma*=friction_units;

  if(getRestart() && !from_checkpoint) {
    readState();
  }

  openFile(cv_file,std::to_string(node+1)+".dat");
  if(node==0) {
    openFile(positions_file,"node_positions.dat");
    openFile(kappa_file,"force_constants.dat");
    openFile(convergence_file,"convergence.dat");
  }
}

void ASM::readGuess(const std::string& name) {
  unique_FILE in(fopenUTF8(name,"r"));
  if(!in) {
    error("cannot open GUESS_FILE "+name);
  }
  int npoints=0;
  if(std::fscanf(in.get(),"%d",&npoints)!=1 || npoints<2) {
    error("GUESS_FILE "+name+" should start with the number of points, at least 2");
  }
  for(int i=0; i<npoints; ++i) {
    std::vector<double> point(ncv);
    for(auto& x : point) {
      if(!readNumber(in.get(),x)) {
        error("GUESS_FILE "+name+" should have "+std::to_string(npoints)+" points with "+std::to_string(ncv)+" CVs");
      }
    }
    guess.push_back(point);
  }
  log.printf("  initial string with %d points read from %s\n",npoints,name.c_str());
}

/// Production step, 1 for the first one. It is zero or negative during the preparation.
/// Steps before engine_start (e.g. negative ones used by the MD code for the initial energy) do not count.
long long ASM::localStep() const {
  return first_local+std::max(0LL,getStep()-engine_start);
}

/// Done at the first step, since the CVs, the masses and the other replicas are not available before
void ASM::initialize() {
  initialized=true;
  for(unsigned i=0; i<getNumberOfAtoms(); ++i) {
    inverse_mass[getAbsoluteIndex(i)]=1.0/getMass(i);
  }
  if(engine_start<0) {
    engine_start=std::max(0LL,getStep());
  }
  if(resumed) {
    if(node==0) {
      readHistory(std::max(0LL,localStep()-1));   // 0.string is written before the preparation
    }
    return;
  }

  first_local=1-preparation_steps;
  Node& own=nodes[node];
  sampleMetric(own.metric);
  for(unsigned k=0; k<ncv; ++k) {
    own.cv[k]=getArgument(k);
  }

  if(guess.size()==nnodes) {
    own.cv=guess[node];
  } else if(!guess.empty()) {
    gatherNodes();
    // a single metric, so that all the replicas place the nodes on the same line
    Matrix<double> metric(ncv,ncv), inverse(ncv,ncv);
    for(auto& n : nodes) {
      metric=weightedSum(1.0,metric,1.0/nnodes,n.metric);
    }
    Invert(metric,inverse);
    makeContinuous(guess);
    std::vector<double> arc(1,0.0);
    for(unsigned i=1; i<guess.size(); ++i) {
      arc.push_back(arc.back()+metricNorm(delta(guess[i-1],guess[i]),inverse));
    }
    own.cv=interpolate(guess,arc,arc.back()*node/(nnodes-1));
  }
  gatherNodes();

  const std::vector<double> arc=arcLengths(continuousString());
  string_length=arc.back();
  for(unsigned i=1; i<nnodes; ++i) {
    if(!(arc[i]>arc[i-1])) {
      error("nodes "+std::to_string(i)+" and "+std::to_string(i+1)+" of the initial string are at the same point: use different initial structures or GUESS_FILE");
    }
  }
  if(std::isnan(kappa_l)) {
    const double half=0.5*string_length/(nnodes-1);
    kappa_l=kbt/(half*half);
  }
  if(std::isnan(kappa_d)) {
    kappa_d=0.5*kappa_l;
  }
  for(unsigned i=0; i<nnodes; ++i) {
    nodes[i].position=arc[i];
    nodes[i].kappa=kappa_l;
  }
  updateRestraint();

  if(node==0) {
    writeString(0);
    writeParameters();
  }
}

void ASM::sampleMetric(Matrix<double>& metric) {
  std::vector<std::map<AtomNumber,Vector>> gradients(ncv);
  for(unsigned i=0; i<ncv; ++i) {
    getPntrToArgument(i)->passGradients(1.0,gradients[i]);
  }
  metric.resize(ncv,ncv);
  metric=0.0;
  for(unsigned i=0; i<ncv; ++i) {
    for(const auto& g : gradients[i]) {
      const auto weight=inverse_mass.find(g.first);
      if(weight==inverse_mass.end()) {
        error("atom "+std::to_string(g.first.serial())+" is used by "+getPntrToArgument(i)->getName()+" but it is not in ATOMS");
      }
      if(!std::isfinite(weight->second)) {
        error("the mass of atom "+std::to_string(g.first.serial())+", used by "+getPntrToArgument(i)->getName()+", is zero or not known");
      }
      for(unsigned j=0; j<=i; ++j) {
        const auto other=gradients[j].find(g.first);
        if(other!=gradients[j].end()) {
          metric(i,j)+=weight->second*dotProduct(g.second,other->second);
        }
      }
    }
    for(unsigned j=0; j<i; ++j) {
      metric(j,i)=metric(i,j);
    }
  }
}

void ASM::updateInverseMetric(unsigned i) {
  Node& n=nodes[i];
  const int info=Invert(n.metric,n.inverse_metric);
  for(unsigned k=0; k<ncv; ++k) {
    // this product does not depend on the units of the CV and is large when the CV depends on the other ones
    const double redundancy=n.metric(k,k)*n.inverse_metric(k,k);
    if(info!=0 || !(redundancy>0.0 && redundancy<1e10)) {
      error("the metric tensor of node "+std::to_string(i+1)+" cannot be inverted: "+getPntrToArgument(k)->getName()+" is constant or depends on the other CVs");
    }
  }
}

/// Collective over all the replicas
void ASM::gatherNodes() {
  std::vector<double> own;
  nodes[node].forEachField([&own](const char*,const double* data,std::size_t n) {
    own.insert(own.end(),data,data+n);
  });
  std::vector<double> all(own.size()*nnodes);
  if(comm.Get_rank()==0) {
    multi_sim_comm.Allgather(own,all);
  }
  comm.Bcast(all,0);
  const double* next=all.data();
  for(unsigned i=0; i<nnodes; ++i) {
    nodes[i].forEachField([&next](const char*,double* data,std::size_t n) {
      std::copy(next,next+n,data);
      next+=n;
    });
    updateInverseMetric(i);
  }
}

std::vector<double> ASM::delta(const std::vector<double>& from,const std::vector<double>& to) const {
  std::vector<double> d(ncv);
  for(unsigned k=0; k<ncv; ++k) {
    d[k]=difference(k,from[k],to[k]);
  }
  return d;
}

/// Remove the jumps across the periodic boundaries between consecutive points
void ASM::makeContinuous(Path& path) const {
  for(unsigned i=1; i<path.size(); ++i) {
    const std::vector<double> d=delta(path[i-1],path[i]);
    for(unsigned k=0; k<ncv; ++k) {
      if(getPntrToArgument(k)->isPeriodic()) {
        path[i][k]=path[i-1][k]+d[k];
      }
    }
  }
}

Path ASM::continuousString() const {
  Path path;
  for(const auto& n : nodes) {
    path.push_back(n.cv);
  }
  makeContinuous(path);
  return path;
}

/// Distance of each node from the first one along the string
std::vector<double> ASM::arcLengths(const Path& path) const {
  std::vector<double> arc(1,0.0);
  for(unsigned i=1; i<nnodes; ++i) {
    const Matrix<double> average=weightedSum(0.5,nodes[i-1].inverse_metric,0.5,nodes[i].inverse_metric);
    arc.push_back(arc.back()+metricNorm(delta(path[i-1],path[i]),average));
  }
  return arc;
}

void ASM::normalizeTangent() {
  Node& own=nodes[node];
  const double norm=metricNorm(own.tangent,own.inverse_metric);
  if(!(norm>0.0)) {
    error("the tangent to the string at node "+std::to_string(node+1)+" is zero");
  }
  for(auto& t : own.tangent) {
    t/=norm;
  }
}

/// Tangent and stiffness of this node
void ASM::updateRestraint() {
  Node& own=nodes[node];
  const Path path=continuousString();
  if(nnodes<4) {
    // too few points for the spline: finite differences
    const std::vector<double>& left=path[node>0 ? node-1 : 0];
    const std::vector<double>& right=path[node+1<nnodes ? node+1 : node];
    for(unsigned k=0; k<ncv; ++k) {
      own.tangent[k]=right[k]-left[k];
    }
  } else {
    std::vector<double> positions;
    for(const auto& n : nodes) {
      positions.push_back(n.position);
    }
    own.tangent=splineTangent(path,positions,own.position);
  }
  normalizeTangent();

  std::vector<double> dual;
  mult(own.inverse_metric,own.tangent,dual);
  for(unsigned i=0; i<ncv; ++i) {
    for(unsigned j=0; j<ncv; ++j) {
      own.stiffness(i,j)=(own.kappa-kappa_d)*dual[i]*dual[j]+kappa_d*own.inverse_metric(i,j);
    }
  }
}

/// Reduce the shift of a node along the string so that it does not reach the next one
double ASM::limitedShift(double shift) const {
  const double gap=shift>0.0 ? nodes[node+1].position-nodes[node].position : nodes[node].position-nodes[node-1].position;
  return gap>0.0 ? shift*std::exp(-4.0*shift*shift/(gap*gap)) : 0.0;
}

void ASM::accumulate(long long step) {
  Node& own=nodes[node];
  std::vector<double> d(ncv);
  for(unsigned k=0; k<ncv; ++k) {
    d[k]=difference(k,own.cv[k],getArgument(k));
  }
  std::vector<double> dual;
  mult(own.inverse_metric,own.tangent,dual);
  const double t=dotProduct(d,dual);
  const double spacing=string_length/(nnodes-1);
  const double offset=spacing*node-own.position-t;

  const long long first=std::max(1LL,start_step);
  if(step==first) {
    own.mean_offset=0.0;
    own.mean_offset2=offset*offset;
  }
  // memory of 100 steps, and as many steps before the averages are used
  own.mean_offset=0.99*own.mean_offset+0.01*offset;
  own.mean_offset2=0.99*own.mean_offset2+0.01*offset*offset;

  for(unsigned k=0; k<ncv; ++k) {
    own.cv_drift[k]+=kappa_d*(d[k]-own.tangent[k]*t);
  }
  own.position_drift+=own.kappa*offset;
  if(step>=first+99 && own.mean_offset2>0.0) {
    own.kappa_drift+=kbt/(0.25*spacing*spacing)-kbt/own.mean_offset2+force_kappa*own.mean_offset*own.mean_offset;
  }
}

/// Collective over all the replicas
void ASM::moveString() {
  Node& own=nodes[node];
  const double dt=getTimeStep()/pace;
  if(free_ends || !terminal) {
    for(unsigned k=0; k<ncv; ++k) {
      own.cv[k]+=own.cv_drift[k]*dt/gamma;
    }
  }
  if(!terminal) {
    own.position+=limitedShift(own.position_drift*dt/position_gamma);
  }
  own.kappa=std::max(own.kappa+own.kappa_drift*dt/force_tau,0.0);
  std::fill(own.cv_drift.begin(),own.cv_drift.end(),0.0);
  own.position_drift=0.0;
  own.kappa_drift=0.0;
  gatherNodes();

  const Path path=continuousString();
  const std::vector<double> arc=arcLengths(path);
  const double stretch=arc.back()/string_length;
  string_length=arc.back();
  const double scale=string_length/nodes.back().position;
  for(unsigned i=0; i<nnodes; ++i) {
    if(!no_rescale_forces) {
      nodes[i].kappa/=stretch*stretch;
    }
    nodes[i].position*=scale;
  }
  if(!terminal) {
    own.cv=interpolate(path,arc,own.position);
  }
  gatherNodes();
  updateRestraint();
  for(unsigned k=0; k<ncv; ++k) {
    own.cv[k]=getPntrToArgument(k)->bringBackInPbc(own.cv[k]);
  }
}

void ASM::calculate() {
  if(!initialized) {
    if(isCalculationOnly()) {
      return;
    }
    initialize();
  }
  double scale=1.0;
  if(preparation_steps>0) {
    scale=std::min(1.0,std::max(0.0,double(localStep()-1+preparation_steps)/preparation_steps));
  }
  const Node& own=nodes[node];
  std::vector<double> d(ncv), force;
  for(unsigned k=0; k<ncv; ++k) {
    d[k]=difference(k,own.cv[k],getArgument(k));
  }
  mult(own.stiffness,d,force);
  double ene=0.0;
  double force2=0.0;
  for(unsigned k=0; k<ncv; ++k) {
    const double f=-scale*force[k];
    setOutputForce(k,f);
    ene-=0.5*f*d[k];
    force2+=f*f;
  }
  setBias(ene);
  value_force2->set(force2);
}

void ASM::update() {
  if(getStep()<engine_start) {
    return;
  }
  const long long step=localStep();
  if(!fixed_string) {
    Matrix<double> sample;
    sampleMetric(sample);
    Matrix<double>& metric=nodes[node].metric;
    metric=weightedSum(1.0-metric_damping,metric,metric_damping,sample);
    updateInverseMetric(node);
    normalizeTangent();
  }
  if(step<=0) {
    return;
  }

  for(unsigned k=0; k<ncv; ++k) {
    cv_file.printf("%15.5e",getArgument(k));
  }
  cv_file.printf("\n");

  if(!fixed_string && step>=start_step) {
    accumulate(step);
    if(step%pace==0) {
      moveString();
    }
  }

  const bool output=!fixed_string && step%wstride==0;
  const bool save=step%state_wstride==0;
  if(output || save) {
    gatherNodes();
  }
  if(node==0) {
    if(output) {
      writeString(step);
      writeParameters();
      writeConvergence();
    }
    if(save) {
      writeState(step);
    }
  }
}

void ASM::openFile(OFile& file,const std::string& name) {
  file.link(*this);
  file.enforceSuffix("");   // the names are already different for each replica
  file.open(dir+name);
}

void ASM::writeString(long long step) {
  const Path path=continuousString();
  OFile file;
  file.enforceBackup();
  openFile(file,std::to_string(step)+".string");
  for(const auto& point : path) {
    for(const auto x : point) {
      file.printf("%15.5e",x);
    }
    file.printf("\n");
  }
  history.emplace_back(step,path);
}

void ASM::writeParameters() {
  for(const auto& n : nodes) {
    positions_file.printf("%15.5f",n.position/nodes.back().position);
    kappa_file.printf("%15.5f",n.kappa);
  }
  positions_file.printf("\n");
  positions_file.flush();
  kappa_file.printf("\n");
  kappa_file.flush();
}

/// After a restart the previous strings are read again from their files
void ASM::readHistory(long long last) {
  for(long long step=0; step<=last; step+=wstride) {
    unique_FILE in(fopenUTF8(dir+std::to_string(step)+".string","r"));
    bool complete=(in!=nullptr);
    Path path(nnodes,std::vector<double>(ncv));
    for(auto& point : path) {
      for(auto& x : point) {
        complete=complete && readNumber(in.get(),x);
      }
    }
    if(complete) {
      history.emplace_back(step,path);
    }
  }
}

void ASM::writeConvergence() {
  convergence_file.rewind();
  for(const auto& previous : history) {
    double distance=0.0;
    for(unsigned i=0; i<nnodes; ++i) {
      distance+=metricNorm(delta(previous.second[i],nodes[i].cv),nodes[i].inverse_metric);
    }
    convergence_file.printf("%8lld%15.5f\n",previous.first,distance/nnodes);
  }
  convergence_file.flush();
}

/// Text file with a header and, for each quantity, its name followed by one line per node
void ASM::writeState(long long step) {
  OFile file;
  file.enforceBackup();
  openFile(file,std::to_string(step)+".ck");
  file.printf("# ASM checkpoint\nversion 5\nlocal_step %lld\nnnodes %u\nncv %u\nK_d %.17g\nstring_length %.17g\n",step,nnodes,ncv,kappa_d,string_length);
  nodes[0].forEachField([&](const std::string& name,const double*,std::size_t) {
    file<<name<<"\n";
    for(auto& n : nodes) {
      n.forEachField([&](const std::string& field,const double* data,std::size_t size) {
        if(field==name) {
          for(std::size_t i=0; i<size; ++i) {
            file.printf(" %.17g",data[i]);
          }
          file.printf("\n");
        }
      });
    }
  });
}

void ASM::readState() {
  unique_FILE in(fopenUTF8(state_rfile,"r"));
  if(!in) {
    error("cannot open STATE_RFILE "+state_rfile);
  }
  int version=0;
  if(std::fscanf(in.get(),"# ASM checkpoint version %d",&version)!=1) {
    error("STATE_RFILE "+state_rfile+" was not written by ASM");
  }
  if(version!=5) {
    error("STATE_RFILE "+state_rfile+" was written by another version of ASM and cannot be used");
  }
  unsigned file_nodes=0, file_ncv=0;
  long long step=0;
  if(std::fscanf(in.get()," local_step %lld nnodes %u ncv %u K_d %lg string_length %lg",&step,&file_nodes,&file_ncv,&kappa_d,&string_length)!=5) {
    error("STATE_RFILE "+state_rfile+" is not complete");
  }
  if(file_nodes!=nnodes || file_ncv!=ncv) {
    error("STATE_RFILE "+state_rfile+" has "+std::to_string(file_nodes)+" nodes and "+std::to_string(file_ncv)+" CVs");
  }
  nodes[0].forEachField([&](const std::string& name,const double*,std::size_t) {
    char word[32]="";
    if(std::fscanf(in.get(),"%31s",word)!=1 || name!=word) {
      error("STATE_RFILE "+state_rfile+" is not valid: "+name+" not found");
    }
    for(auto& n : nodes) {
      n.forEachField([&](const std::string& field,double* data,std::size_t size) {
        for(std::size_t i=0; field==name && i<size; ++i) {
          if(!readNumber(in.get(),data[i])) {
            error("STATE_RFILE "+state_rfile+" is not complete");
          }
        }
      });
    }
  });
  for(unsigned i=0; i<nnodes; ++i) {
    updateInverseMetric(i);
  }
  first_local=step+1;
  resumed=true;
  log.printf("  state after production step %lld read from %s\n",step,state_rfile.c_str());
}

void ASM::writeCheckpoint(CheckpointWriter& w) {
  w.write("initialized",initialized);
  if(!initialized) {
    return;
  }
  w.write("first_local",first_local);
  w.write("engine_start",engine_start);
  w.write("K_d",kappa_d);
  w.write("string_length",string_length);
  for(unsigned i=0; i<nnodes; ++i) {
    w.beginSection("node"+std::to_string(i));
    nodes[i].forEachField([&w](const char* name,const double* data,std::size_t n) {
      w.write(name,std::vector<double>(data,data+n));
    });
    w.endSection();
  }
}

void ASM::readCheckpoint(CheckpointReader& r) {
  if(!r.get<int>("initialized")) {
    return;
  }
  r.read("first_local",first_local);
  r.read("engine_start",engine_start);
  r.read("K_d",kappa_d);
  r.read("string_length",string_length);
  for(unsigned i=0; i<nnodes; ++i) {
    r.beginSection("node"+std::to_string(i));
    nodes[i].forEachField([&](const char* name,double* data,std::size_t n) {
      std::vector<double> stored;
      r.read(name,stored);
      if(stored.size()!=n) {
        error("the checkpoint was written with a different number of CVs");
      }
      std::copy(stored.begin(),stored.end(),data);
    });
    r.endSection();
    updateInverseMetric(i);
  }
  resumed=true;
}

}
}
