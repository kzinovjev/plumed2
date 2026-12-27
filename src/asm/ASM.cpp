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
#include "tools/Communicator.h"
#include "tools/Matrix.h"
#include "tools/Units.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace PLMD {
namespace asm_module {

//+PLUMEDOC BIAS ASM
/*
Restrain each replica to a node of a string in collective-variable space, for the adaptive string method.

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
`PREPARATION_STEPS`. The stiffness matrix combines $K_{l,i}$
(`FORCE_CONSTANT_L`) along the unit tangent $\mathbf{n}_i$ with the orthogonal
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

is calculated at the first step. The nodes are the CVs of the replicas at that step.
Distances use $\mathbf{M}^{-1}$ in units of $\text{length}\cdot\sqrt{\text{mass}}$,
allowing different CVs to be combined.

## Replicas

All $N$ replicas must have the same `ASM` input, and each keeps its node. The
MD code handles replica exchange by swapping coordinates while biases stay on
their replicas. Bias evaluations for an exchange leave the string unchanged.

## Examples

Run four replicas in two distances from their initial structures:

```plumed
#SETTINGS NREPLICAS=4
d1: DISTANCE ATOMS=1,2
d2: DISTANCE ATOMS=3,4
asm: ASM ARG=d1,d2 ATOMS=1-4 TEMP=300
PRINT ARG=asm.bias,asm.force2 FILE=colvar STRIDE=10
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
    Matrix<double> metric;          // M
    Matrix<double> inverse_metric;  // always the inverse of metric
    Matrix<double> stiffness;       // B
    double position=0.0;            // along the string
    double kappa=0.0;               // K_l
/// All the data of a node: f(name, pointer to the data, number of elements)
    template<class F> void forEachField(F f);
  };

  unsigned ncv;
  unsigned nnodes;
  unsigned node;
  std::vector<Node> nodes;     // this replica changes only its own node, gatherNodes() updates the others
  double string_length=0.0;

  double kbt;
  double kappa_l=std::numeric_limits<double>::quiet_NaN();   // from input, NaN if not given
  double kappa_d=std::numeric_limits<double>::quiet_NaN();

  long long preparation_steps;
// production step first_local corresponds to step engine_start of the MD code
  long long first_local=0;
  long long engine_start=-1;
  bool initialized=false;

  std::map<AtomNumber,double> inverse_mass;

  Value* value_force2=nullptr;

  long long localStep() const;
  void initialize();

  void sampleMetric(Matrix<double>& metric);
  void updateInverseMetric(unsigned i);
  void gatherNodes();
  std::vector<double> delta(const std::vector<double>& from,const std::vector<double>& to) const;
  Path continuousString() const;
  void makeContinuous(Path& path) const;
  std::vector<double> arcLengths(const Path& path) const;
  void normalizeTangent();
  void updateRestraint();
public:
  static void registerKeywords(Keywords& keys);
  explicit ASM(const ActionOptions&);
  void calculate() override;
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

}

template<class F>
void ASM::Node::forEachField(F f) {
  f("string",cv.data(),cv.size());
  f("Mav",metric.getVector().data(),metric.getVector().size());
  f("pos",&position,1);
  f("K_l",&kappa,1);
  f("n",tangent.data(),tangent.size());
  f("B",stiffness.getVector().data(),stiffness.getVector().size());
}

void ASM::registerKeywords(Keywords& keys) {
  Bias::registerKeywords(keys);
  ActionAtomistic::registerKeywords(keys);
  keys.add("atoms","ATOMS","the atoms on which the CVs depend, whose masses enter the metric tensor, by default all the atoms of the MD code");
  keys.add("optional","TEMP","the system temperature, needed only if the MD code does not pass it to PLUMED");
  keys.add("optional","PREPARATION_STEPS","the number of steps over which the restraint ramps linearly from zero to full strength, by default those in 1 ps");
  keys.add("optional","FORCE_CONSTANT_L","the initial force constant along the string, in energy/(mass*length^2), by default kBT divided by the square of half the initial spacing between consecutive nodes");
  keys.add("optional","FORCE_CONSTANT_D","the force constant orthogonal to the string, in energy/(mass*length^2), by default half the initial FORCE_CONSTANT_L. Setting it to 0 disables the orthogonal force and orthogonal node motion");
  keys.addOutputComponent("force2","default","scalar","the instantaneous value of the squared force due to this bias potential");
  keys.addDOI("10.1021/acs.jpca.7b10842");
}

ASM::ASM(const ActionOptions& ao):
  PLUMED_BIAS_INIT(ao),
  ActionAtomistic(ao),
  ncv(getNumberOfArguments()),
  nnodes(getNumberOfReplicas()),
  node(getReplicaIndex()) {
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

  const double ps=1.0/getUnits().getTime();

  if(!(getTimeStep()>0.0)) {
    error("the time step should be positive");
  }
  preparation_steps=std::llround(ps/getTimeStep());
  parse("PREPARATION_STEPS",preparation_steps);
  if(preparation_steps<0) {
    error("PREPARATION_STEPS should not be negative");
  }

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

  addComponent("force2");
  componentIsNotPeriodic("force2");
  value_force2=getPntrToComponent("force2");

  nodes.resize(nnodes);
  for(auto& n : nodes) {
    n.cv.assign(ncv,0.0);
    n.tangent.assign(ncv,0.0);
    n.metric.resize(ncv,ncv);
    n.inverse_metric.resize(ncv,ncv);
    n.stiffness.resize(ncv,ncv);
  }

  requestAtoms(atoms,false);

  log.printf("  string with %u nodes in the space of %u CVs, this replica owns node %u\n",nnodes,ncv,node+1);
  log.printf("  %lld preparation steps\n",preparation_steps);
  log<<"  Bibliography "<<cite("Zinovjev and Tunon, J. Phys. Chem. A 121, 9764 (2017)")<<"\n";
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

  first_local=1-preparation_steps;
  Node& own=nodes[node];
  sampleMetric(own.metric);
  for(unsigned k=0; k<ncv; ++k) {
    own.cv[k]=getArgument(k);
  }
  gatherNodes();

  const std::vector<double> arc=arcLengths(continuousString());
  string_length=arc.back();
  for(unsigned i=1; i<nnodes; ++i) {
    if(!(arc[i]>arc[i-1])) {
      error("nodes "+std::to_string(i)+" and "+std::to_string(i+1)+" of the initial string are at the same point: use different initial structures");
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

}
}
