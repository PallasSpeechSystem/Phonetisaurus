/*
 LatticePruner.cpp 

 Copyright (c) [2012-], Josef Robert Novak
 All rights reserved.

 Redistribution and use in source and binary forms, with or without
  modification, are permitted #provided that the following conditions
  are met:

  * Redistributions of source code must retain the above copyright 
    notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above 
    copyright notice, this list of #conditions and the following 
    disclaimer in the documentation and/or other materials provided 
    with the distribution.

 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS 
 "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT 
 LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS 
 FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE 
 COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, 
 INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES 
 (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR 
 SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) 
 HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, 
 STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) 
 ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED 
 OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 */
using namespace std;
#include "include/LatticePruner.h"
#include <cmath>

namespace {
constexpr double kForbiddenPenalty = 999.0;
}


LatticePruner::LatticePruner( ){
  //Default constructor
}

LatticePruner::LatticePruner( LabelData _penalties, TropicalWeight _beam, int _nbest, bool _fb, bool _penalize, double _penalty_delete, double _penalty_insert, double _penalty_substitute ) {
  penalties = _penalties;
  penalize  = _penalize;
  beam      = _beam;
  nbest     = _nbest;
  fb        = _fb;
  penalty_delete = _penalty_delete;
  penalty_insert = _penalty_insert;
  penalty_substitute = _penalty_substitute;
}

LatticePruner::LatticePruner( TropicalWeight _beam, int _nbest, bool _fb ) {
  //TODO
  beam     = _beam;
  nbest    = _nbest;
  fb       = _fb;
  penalize = false;
  penalty_delete = 0.0;
  penalty_insert = 0.0;
  penalty_substitute = 0.0;
}

void LatticePruner::preprocess_fst( VectorFst<StdArc>* fst ) const {
  /*
    Apply penalization, forward-backward reweighting and beam pruning.
  */
  if( penalize || penalty_delete > 0.0 || penalty_insert > 0.0 ||
      penalty_substitute > 0.0 )
    _penalize_arcs( fst );

  if( fb==true )
    _forward_backward( fst );

  if( beam != TropicalWeight::Zero() )
    Prune( fst, beam );
}

void LatticePruner::prune_fst( VectorFst<StdArc>* fst ) const {
  /*
    Apply several optional pruning heuristics to the lattice and extract
    the requested N-best paths.
  */
  preprocess_fst( fst );
  if( nbest > 0 )
    *fst = _nbest_prune( fst );
  return;
}

VectorFst<StdArc> LatticePruner::_nbest_prune( VectorFst<StdArc>* fst ) const {
  /* 
     This is just a destructive wrapper for the OpenFst ShortestPath 
     implementation.  I wish they'd implement desctructive versions of
     all the algos in the library...
  */
  VectorFst<StdArc> sfst;

  ShortestPath( *fst, &sfst, nbest );  

  return sfst;
}

void LatticePruner::_forward_backward( VectorFst<StdArc>* fst ) const {
  /*
    OpenFst-based implementation of forward-backward lattice pruning based on,
       Sixtus and Ortmanns, "HIGH QUALITY WORD GRAPHS USING FORWARD-BACKWARD PRUNING", 1999

    Note-to-self: It seems to give consistent WER and PER improvements so I guess I 
     got the implementation right, but it seems like maybe it was too easy.
  */
  //Setup
  VectorFst<LogArc>* pfst = new VectorFst<LogArc>();
  VectorFst<LogArc>* lfst = new VectorFst<LogArc>();
  vector<LogWeight>  alpha, beta;

  ArcMap(*fst, lfst, StdToLogMapper());

  //Normalize so that subsequent operations don't go crazy
  Push<LogArc, REWEIGHT_TO_FINAL>(*lfst, pfst, kPushWeights);
  for( StateIterator<VectorFst<LogArc> > siter(*pfst); !siter.Done(); siter.Next() ){
    size_t i = siter.Value();
    if( pfst->Final(i)!=LogArc::Weight::Zero() ){
      pfst->SetFinal(i,LogArc::Weight::One());
    }
  }

  //Compute Forward and Backward probabilities
  ShortestDistance( *pfst, &alpha );
  ShortestDistance( *pfst, &beta, true );

  //Compute arc posteriors.  This is the same as the Expectation step.
  for( StateIterator<VectorFst<LogArc> > siter(*pfst); !siter.Done(); siter.Next() ){
    LogArc::StateId q = siter.Value();
    for( MutableArcIterator<VectorFst<LogArc> > aiter(pfst,q); !aiter.Done(); aiter.Next() ){
      LogArc    arc   = aiter.Value();
      LogWeight gamma = Divide(Times(Times(alpha[q], arc.weight), beta[arc.nextstate]), beta[0]);

      if( gamma.Value()==gamma.Value() ){
        arc.weight = gamma;
        aiter.SetValue(arc);
      }
    }
  }

  ArcMap(*pfst, fst, LogToStdMapper()); 

  delete lfst;
  delete pfst;
  return;
}

void LatticePruner::_penalize_arcs( VectorFst<StdArc>* fst ) const {

  for( StateIterator<VectorFst<StdArc> > siter(*fst); !siter.Done(); siter.Next() ){
    StdArc::StateId q = siter.Value();
    for( MutableArcIterator<VectorFst<StdArc> > aiter(fst,q); !aiter.Done(); aiter.Next() ){
      StdArc     arc = aiter.Value();
      LabelData::const_iterator pit = penalties.find(arc.ilabel);
      if( pit == penalties.end() )
        continue;
      const LabelDatum& ld = pit->second;
      double w;
      if( penalize && ld.lhs > 1 && ld.rhs > 1 )
        w = kForbiddenPenalty;
      else
        w = ApplyAlignmentPenalty(arc.weight.Value(), ld, penalize,
                                  penalty_delete, penalty_insert,
                                  penalty_substitute);
      if( penalize &&
          (w == LogWeight::Zero().Value() || !std::isfinite(w) || w != w) )
        w = kForbiddenPenalty;
      arc.weight = static_cast<float>(w);
      aiter.SetValue(arc);
    }
  }

  return;
}

