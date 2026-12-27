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
#include "function/Function.h"
#include "core/ActionRegister.h"
#include "tools/FileTools.h"
#include "tools/Matrix.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace PLMD {
namespace asm_module {

//+PLUMEDOC FUNCTION FUNCPATHASM
/*
Calculate path collective variables along a string using per-point inverse metric tensors.

Given $N$ reference points $\{\mathbf{p}_i\}_{i=0}^{N-1}$ in the space of
scalar CVs $\mathbf{x}$ (`ARG`), with arc lengths $\{\ell_i\}$ and inverse
metric tensors $\{\mathbf{M}_i^{-1}\}$, this action computes the progress $s$
and distance $z$:

$$
s = \frac{\sum_i \ell_i\, w_i}{\sum_j w_j}, \qquad
z = -\frac{1}{\lambda}\,\ln\sum_j w_j, \qquad
w_i = \exp(-\lambda\, d_i),
$$

where $d_i = \sqrt{(\mathbf{x}-\mathbf{p}_i)^\top\,\mathbf{M}_i^{-1}\,(\mathbf{x}-\mathbf{p}_i)}$.
Unlike [FUNCPATHGENERAL](FUNCPATHGENERAL.md) and
[FUNCPATHMSD](FUNCPATHMSD.md), each point has its own inverse metric tensor
and the weights decay with $d_i$ rather than $d_i^2$. Periodicity of the CVs is
taken into account, while `s` and `z` are non-periodic and have analytical
derivatives.

The points and inverse tensors must match the active CV units. Here $\lambda$
has inverse units of $d_i$ and $s$ has the units of $\ell_i$. The plain-text
`REFERENCE` file is whitespace-separated:

```
nCV  npoints  lambda
arc[0]  arc[1]  ...  arc[npoints-1]
p[0][0]      p[0][1]      ...  p[0][nCV-1]
...
Minv[0]   (nCV*nCV values)
...
Minv[npoints-1]
```

## Umbrella sampling from ASM

Take the final part of a converged [ASM](ASM.md) run where the string has
stabilized. Bring periodic CVs to the same image, average the `STEP.string`
files and the `Mav` tensors from the `.ck` files, and invert each averaged
tensor. Interpolate several points between consecutive nodes and extend the
path beyond both ends so $s$ stays defined there. Interpolate the inverse
tensors linearly between nodes and keep them constant beyond both ends.

Measure the arc length between consecutive points with the mean of their two
inverse tensors, and set `lambda` to the inverse of that distance. Keep `arc`
in arc-length units rather than normalized, with 0 at the first node and
negative values before it. For each node, apply a [RESTRAINT](RESTRAINT.md) on
`s`. Set `AT` to its averaged `node_positions.dat` value times the arc length
of the last node on this path, and `KAPPA` to its averaged
`force_constants.dat` value. No other conversion is needed.

## Examples

This input computes `s` and `z` along `extras/asm_pathCV.def` and restrains `s`:

```plumed
#SETTINGS INPUTFILES=extras/asm_pathCV.def
t1: TORSION ATOMS=1,2,3,4
t2: TORSION ATOMS=3,4,5,6
mypath: FUNCPATHASM ARG=t1,t2 REFERENCE=extras/asm_pathCV.def
PRINT ARG=mypath.s,mypath.z FILE=colvar
RESTRAINT ARG=mypath.s AT=0.5 KAPPA=10.0
```

*/
//+ENDPLUMEDOC

class FuncPathASM : public function::Function {
  unsigned ncv;
  unsigned npoints;
  double   lambda;
  std::vector<double>              arc;    // [npoints]
  std::vector<std::vector<double>> path;   // [npoints][ncv]
  std::vector<Matrix<double>>      Minv;   // [npoints], each ncv*ncv

public:
  explicit FuncPathASM(const ActionOptions&);
  void calculate() override;
  static void registerKeywords(Keywords& keys);
};

PLUMED_REGISTER_ACTION(FuncPathASM, "FUNCPATHASM")

void FuncPathASM::registerKeywords(Keywords& keys) {
  Function::registerKeywords(keys);
  keys.add("compulsory", "REFERENCE",
           "the plain-text file containing the path points, arc lengths, inverse metric tensors, and lambda");
  keys.addOutputComponent("s", "default", "scalar", "the progress along the path");
  keys.addOutputComponent("z", "default", "scalar", "the distance from the path");
  keys.addDOI("10.1021/acs.jpca.7b10842");
}

FuncPathASM::FuncPathASM(const ActionOptions& ao):
  Action(ao),
  Function(ao) {

  std::string reference;
  parse("REFERENCE",reference);
  checkRead();

  unique_FILE file(fopenUTF8(reference,"r"));
  if(!file) {
    error("cannot open REFERENCE file "+reference);
  }
  int file_ncv=0, file_npoints=0;
  if(std::fscanf(file.get(),"%d %d %lg",&file_ncv,&file_npoints,&lambda)!=3) {
    error("REFERENCE file "+reference+" should start with the number of CVs, the number of points and lambda");
  }
  if(file_ncv!=static_cast<int>(getNumberOfArguments())) {
    error("REFERENCE file "+reference+" has "+std::to_string(file_ncv)+" CVs, but ARG has "+std::to_string(getNumberOfArguments()));
  }
  if(file_npoints<2) {
    error("REFERENCE file "+reference+" should have at least 2 points");
  }
  if(!(lambda>0.0)) {
    error("lambda in REFERENCE file "+reference+" should be positive");
  }
  ncv=file_ncv;
  npoints=file_npoints;

  auto read=[&](double& x) {
    if(std::fscanf(file.get(),"%lg",&x)!=1 || !std::isfinite(x)) {
      error("REFERENCE file "+reference+" should have "+std::to_string(npoints)+" arc lengths, points and inverse metric tensors");
    }
  };
  arc.resize(npoints);
  for(auto& a : arc) {
    read(a);
  }
  path.assign(npoints,std::vector<double>(ncv));
  for(auto& point : path) {
    for(auto& x : point) {
      read(x);
    }
  }
  Minv.assign(npoints,Matrix<double>(ncv,ncv));
  for(unsigned i=0; i<npoints; ++i) {
    for(unsigned j=0; j<ncv; ++j) {
      for(unsigned k=0; k<ncv; ++k) {
        read(Minv[i](j,k));
      }
      // the derivatives are correct only for symmetric tensors, the tolerance is for the rounding in the file
      for(unsigned k=0; k<j; ++k) {
        if(std::fabs(Minv[i](j,k)-Minv[i](k,j))>1e-3*std::sqrt(std::fabs(Minv[i](j,j)*Minv[i](k,k)))) {
          error("the inverse metric tensor of point "+std::to_string(i+1)+" in REFERENCE file "+reference+" is not symmetric");
        }
      }
    }
    std::vector<double> factor;
    if(!choleskyFactorization(Minv[i],factor)) {
      error("the inverse metric tensor of point "+std::to_string(i+1)+" in REFERENCE file "+reference+" is not positive definite");
    }
  }

  log.printf("  ASM path: %u points in %u-dim CV space, lambda=%g, source=%s\n",
             npoints, ncv, lambda, reference.c_str());
  log<<"  Bibliography "<<cite("Zinovjev and Tunon, J. Phys. Chem. A 121, 9764 (2017)")<<"\n";

  addComponentWithDerivatives("s");
  componentIsNotPeriodic("s");
  addComponentWithDerivatives("z");
  componentIsNotPeriodic("z");
}

void FuncPathASM::calculate() {
  std::vector<double> dist(npoints);
  std::vector<std::vector<double>> Mdx(npoints, std::vector<double>(ncv));

  // Per-node distance and Minv·(x − p_i)
  for(unsigned i=0; i<npoints; ++i) {
    std::vector<double> dx(ncv);
    for(unsigned j=0; j<ncv; ++j) {
      dx[j] = difference(j, path[i][j], getArgument(j));
    }
    mult(Minv[i], dx, Mdx[i]);
    dist[i] = std::sqrt(std::max(0.0, dotProduct(dx, Mdx[i])));
  }

  // Log-sum-exp shift for stability
  const double dmin = *std::min_element(dist.begin(), dist.end());
  std::vector<double> w(npoints);
  double sumw = 0.0;
  for(unsigned i=0; i<npoints; ++i) {
    w[i] = std::exp(-lambda * (dist[i] - dmin));
    sumw += w[i];
  }
  const double inv_sumw = 1.0 / sumw;

  double s_val = 0.0;
  for(unsigned i=0; i<npoints; ++i) {
    s_val += arc[i] * w[i] * inv_sumw;
  }
  const double z_val = -std::log(sumw) / lambda + dmin;

  Value* val_s = getPntrToComponent("s");
  Value* val_z = getPntrToComponent("z");
  val_s->set(s_val);
  val_z->set(z_val);

  // Mdx_ij is the j-th component of  Minv_i · (x - p_i) ; ∂d_i/∂x_j = Mdx_ij/d_i.
  //   ∂z/∂x_j = (1/Σ_k w_k) · Σ_i w_i · Mdx_ij / d_i
  //   ∂s/∂x_j = λ · (1/Σ_k w_k) · Σ_i (s - arc_i) · w_i · Mdx_ij / d_i
  for(unsigned j=0; j<ncv; ++j) {
    double dz = 0.0, ds = 0.0;
    for(unsigned i=0; i<npoints; ++i) {
      if(!(dist[i] > 0.0)) {
        continue;   // the direction is not defined on the point
      }
      const double t = w[i] * Mdx[i][j] / dist[i] * inv_sumw;
      dz += t;
      ds += (s_val - arc[i]) * t;
    }
    setDerivative(val_z, j, dz);
    setDerivative(val_s, j, lambda * ds);
  }
}

}
}
