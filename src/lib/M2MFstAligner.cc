/*
 M2MFstAligner.cpp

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
#include "include/M2MFstAligner.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
constexpr double kDeletionInitWeight = 99.0;
constexpr double kForbiddenPenalty = 99.0;

vector<vector<string>> join_subsequences (const vector<string>& seq,
                                          unsigned int max_len,
                                          const string& sep) {
  vector<vector<string>> joined (seq.size ());
  for (size_t i = 0; i < seq.size (); i++) {
    const size_t limit = std::min<size_t> (
      max_len, seq.size () - i
    );
    joined[i].reserve (limit);
    string acc;
    for (size_t k = 1; k <= limit; k++) {
      if (k > 1)
        acc += sep;
      acc += seq[i + k - 1];
      joined[i].push_back (acc);
    }
  }
  return joined;
}
}


M2MFstAligner::M2MFstAligner ()
  : seq1_del (false), seq2_del (false), seq1_max (0), seq2_max (0),
    penalize (false), penalize_em (false), restrict (false), grow (false),
    unknown_floor (false), unknown_weight (10.0), smoothing (0.0),
    penalty_delete (0.0), penalty_insert (0.0), penalty_substitute (0.0),
    grow_max (0), num_threads (1), isyms (nullptr),
    log_likelihood_ (0.0), prev_log_likelihood_ (0.0),
    has_prev_log_likelihood_ (false), expectation_ran_ (false) {
  //Default constructor
}

M2MFstAligner::~M2MFstAligner () {
  delete isyms;
}

M2MFstAligner::M2MFstAligner (bool seq1_del, bool seq2_del,
                  unsigned int seq1_max, unsigned int seq2_max,
                  string seq1_sep, string seq2_sep,
                  string s1s2_sep, string eps, string skip,
                  bool penalize, bool penalize_em,
                  bool restrict, bool grow)
  : seq1_del (seq1_del), seq2_del (seq2_del), seq1_max (seq1_max),
    seq2_max (seq2_max), seq1_sep (seq1_sep), seq2_sep (seq2_sep),
    s1s2_sep (s1s2_sep), eps (eps), skip (skip), penalize (penalize),
    penalize_em (penalize_em), restrict (restrict), grow (grow),
    unknown_floor (false), unknown_weight (10.0), smoothing (0.0),
    penalty_delete (0.0), penalty_insert (0.0), penalty_substitute (0.0),
    grow_max (0), num_threads (1), isyms (nullptr), log_likelihood_ (0.0),
    prev_log_likelihood_ (0.0), has_prev_log_likelihood_ (false),
    expectation_ran_ (false) {

  //Base constructor.  Determine whether or not to allow deletions in
  //seq1 and seq2 as well as the maximum allowable subsequence size.
  skipSeqs.insert (0);
  isyms = new SymbolTable("syms");

  //Add all the important symbols to the table.  We can store these
  // in the model that we train and then attach them to the fst model
  // if we want to use it later on.
  //Thus, in addition to eps->0, we reserve symbol ids 1-4 as well.
  isyms->AddSymbol (eps);
  isyms->AddSymbol (skip);

  //The '_' as a separator here is dangerous
  isyms->AddSymbol (seq1_sep + "_" + seq2_sep);
  isyms->AddSymbol (s1s2_sep);
  string s1_del_str = seq1_del ? "true" : "false";
  string s2_del_str = seq2_del ? "true" : "false";
  string s1_max_str = itoas (seq1_max);
  string s2_max_str = itoas (seq2_max);
  string model_params = s1_del_str + "_" + s2_del_str + "_" \
    + s1_max_str + "_" + s2_max_str;
  isyms->AddSymbol (model_params);
  total     = LogWeight::Zero ();
  prevTotal = LogWeight::Zero ();
  //penalties.set_empty_key(0);
}

M2MFstAligner::M2MFstAligner (string model_file, bool penalize,
                  bool penalize_em, bool restrict, bool unknown_floor,
                  double unknown_weight)
  : seq1_del (false), seq2_del (false), seq1_max (0), seq2_max (0),
    penalize (penalize), penalize_em (penalize_em), restrict (restrict),
    grow (false), unknown_floor (unknown_floor),
    unknown_weight (unknown_weight), smoothing (0.0),
    penalty_delete (0.0), penalty_insert (0.0), penalty_substitute (0.0),
    grow_max (0), num_threads (1), isyms (nullptr), log_likelihood_ (0.0),
    prev_log_likelihood_ (0.0), has_prev_log_likelihood_ (false),
    expectation_ran_ (false) {
  /*
    Initialize the aligner with a previously trained model.
    The model requires that the first several symbols in the
    symbols table contain the separator and other bookkeeping info.
  */
  VectorFst<LogArc>* model = VectorFst<LogArc>::Read (model_file);
  if (model == nullptr)
    throw runtime_error ("Failed to read alignment model: " + model_file);
  if (model->InputSymbols () == nullptr) {
    delete model;
    throw runtime_error ("Alignment model has no input symbol table: " +
                         model_file);
  }

  isyms = model->InputSymbols ()->Copy ();
  for (StateIterator<VectorFst<LogArc> > siter (*model);
       !siter.Done (); siter.Next ()) {

    LogArc::StateId q = siter.Value ();
    for( ArcIterator<VectorFst<LogArc> > aiter (*model, q);
     !aiter.Done (); aiter.Next ()) {

      const LogArc& arc = aiter.Value ();
      alignment_model.insert (pair<LogArc::Label, LogWeight>
                  (arc.ilabel,arc.weight));
    }
  }
  delete model;

  int i = 0;
  eps   = isyms->Find (i);//Can't write '0' here for some reason...
  skip  = isyms->Find (1);
  string tie = "_"; //tie to pack parameters

  string sseps = isyms->Find (2);
  vector<string> seps = tokenize_utf8_string (&sseps, &tie);
  if (seps.size () < 2)
    throw runtime_error ("Invalid separator metadata in alignment model: " +
                         model_file);
  seq1_sep = seps [0];
  seq2_sep = seps [1];
  s1s2_sep = isyms->Find (3);

  string sparams = isyms->Find (4);
  vector<string> params = tokenize_utf8_string (&sparams, &tie);
  if (params.size () < 4)
    throw runtime_error ("Invalid parameter metadata in alignment model: " +
                         model_file);
  seq1_del = params [0].compare ("true") ? false : true;
  seq2_del = params [1].compare ("true") ? false : true;
  seq1_max = atoi (params [2].c_str ());
  seq2_max = atoi (params [3].c_str ());
}

void M2MFstAligner::write_model (string model_file) {
  /*
    Write the alignment model to disk using a single-state WFSA.
  */
  VectorFst<LogArc> model;
  model.AddState ();
  model.SetStart (0);
  model.SetFinal (0, LogWeight::One ());

  map<LogArc::Label,LogWeight>::iterator it;
  for (it = alignment_model.begin (); it != alignment_model.end (); it++)
    model.AddArc (0, LogArc( (*it).first, (*it).first, (*it).second, 0));

  model.SetInputSymbols (isyms);
  model.Write (model_file);

  return;
}

void M2MFstAligner::expectation () {
  /*
    Here we compute the arc posteriors.  This routine is almost
    fun to implement in the FST paradigm.
  */
  log_likelihood_ = 0.0;
  const unsigned int nfsts = fsas.size ();
  if (nfsts == 0) {
    expectation_ran_ = true;
    return;
  }
  vector<double> entry_ll (nfsts, 0.0);

  auto process_entry = [&] (unsigned int i, vector<LogWeight>& alpha,
                            vector<LogWeight>& beta, auto& counts,
                            LogWeight& count_total) {
    const double weight =
      i < entry_weights.size () ? entry_weights [i] : 1.0;
    const LogWeight weight_scale (
      static_cast<float> (-std::log (weight)));
    const VectorFst<LogArc>& fst = fsas.at (i);
    alpha.clear ();
    beta.clear ();
    ShortestDistance (fst, &alpha);
    ShortestDistance (fst, &beta, true);
    if (!beta.empty () && std::isfinite (beta[0].Value ()))
      entry_ll[i] = -static_cast<double> (beta[0].Value ()) * weight;

    for (StateIterator<VectorFst<LogArc> > siter (fst);
         !siter.Done (); siter.Next ()) {
      const LogArc::StateId q = siter.Value ();
      for (ArcIterator<VectorFst<LogArc> > aiter (fst, q);
           !aiter.Done (); aiter.Next ()) {
        const LogArc& arc = aiter.Value ();
        const LogWeight gamma = Times (Divide (
                                   Times (Times (alpha [q], arc.weight),
                                   beta [arc.nextstate]), beta [0]
                                 ), weight_scale);
        if (gamma.Value () == gamma.Value ()) {
          auto it = counts.find (arc.ilabel);
          if (it == counts.end ())
            counts.emplace (arc.ilabel, gamma);
          else
            it->second = Plus (it->second, gamma);
          count_total = Plus (count_total, gamma);
        }
      }
    }
  };

  int nthreads = num_threads < 1 ? 1 : num_threads;
  if (static_cast<unsigned int> (nthreads) > nfsts)
    nthreads = static_cast<int> (nfsts);

#ifdef _OPENMP
  if (nthreads > 1) {
    vector<unordered_map<LogArc::Label, LogWeight>> local_counts (nthreads);
    vector<LogWeight> local_totals (nthreads, LogWeight::Zero ());
    #pragma omp parallel num_threads(nthreads)
    {
      const int tid = omp_get_thread_num ();
      auto& counts = local_counts[tid];
      counts.reserve (1024);
      LogWeight& count_total = local_totals[tid];
      vector<LogWeight> alpha, beta;
      #pragma omp for schedule(static)
      for (int i = 0; i < static_cast<int> (nfsts); i++)
        process_entry (static_cast<unsigned int> (i), alpha, beta,
                       counts, count_total);
    }
    for (int t = 0; t < nthreads; t++) {
      for (const auto& kv : local_counts[t]) {
        auto it = prev_alignment_model.find (kv.first);
        if (it == prev_alignment_model.end ())
          prev_alignment_model.emplace (kv.first, kv.second);
        else if (it->second == LogWeight::Zero ())
          it->second = kv.second;
        else
          it->second = Plus (it->second, kv.second);
      }
      total = Plus (total, local_totals[t]);
    }
  } else
#endif
  {
    vector<LogWeight> alpha, beta;
    for (unsigned int i = 0; i < nfsts; i++) {
      process_entry (i, alpha, beta, prev_alignment_model, total);
    }
  }

  for (unsigned int i = 0; i < nfsts; i++)
    log_likelihood_ += entry_ll[i];
  expectation_ran_ = true;
}

float M2MFstAligner::maximization (bool lastiter) {
  // Maximization. Standard approach is simple count normalization.
  // The 'penalize' option penalizes links by total length.  Results
  // seem to be inconclusive. Probably get an improvement by
  // distinguishing between gaps and insertions, etc.
  float change = 0.0f;
  if (expectation_ran_) {
    if (has_prev_log_likelihood_)
      change = static_cast<float> (fabs (log_likelihood_ -
                                         prev_log_likelihood_));
    prev_log_likelihood_ = log_likelihood_;
    has_prev_log_likelihood_ = true;
    expectation_ran_ = false;
  }
  prevTotal = total;
  if (smoothing > 0.0 && std::isfinite (total.Value ())) {
    const double total_count =
      std::exp (-static_cast<double> (total.Value ()));
    size_t vocab = 0;
    for (map<LogArc::Label,LogWeight>::iterator it =
           prev_alignment_model.begin ();
         it != prev_alignment_model.end (); it++)
      ++vocab;
    const double denom = total_count + smoothing * static_cast<double> (vocab);
    for (map<LogArc::Label,LogWeight>::iterator it =
           prev_alignment_model.begin ();
         it != prev_alignment_model.end (); it++) {
      double count = std::isfinite (it->second.Value ())
        ? std::exp (-static_cast<double> (it->second.Value ()))
        : 0.0;
      double prob = denom > 0.0 ? (count + smoothing) / denom : 0.0;
      alignment_model [it->first] =
        LogWeight (prob > 0.0 ? static_cast<float> (-std::log (prob))
                              : kForbiddenPenalty);
      it->second = LogWeight::Zero ();
    }
  } else if (smoothing > 0.0) {
    for (map<LogArc::Label,LogWeight>::iterator it =
           prev_alignment_model.begin ();
         it != prev_alignment_model.end (); it++) {
      const size_t vocab = prev_alignment_model.size ();
      const double prob = 1.0 / std::max<size_t> (vocab, 1);
      alignment_model [it->first] =
        LogWeight (static_cast<float> (-std::log (prob)));
      it->second = LogWeight::Zero ();
    }
  } else {
    for (map<LogArc::Label,LogWeight>::iterator it =
           prev_alignment_model.begin ();
         it != prev_alignment_model.end (); it++) {
      alignment_model [(*it).first] = Divide ((*it).second, total);
      (*it).second = LogWeight::Zero ();
    }
  }

  vector<LogWeight> dense_model (isyms->NumSymbols (), LogWeight::Zero ());
  for (map<LogArc::Label, LogWeight>::const_iterator it =
         alignment_model.begin (); it != alignment_model.end (); it++) {
    if (it->first >= 0 &&
        static_cast<size_t> (it->first) < dense_model.size ())
      dense_model[it->first] = it->second;
  }
  const int nthreads = num_threads < 1 ? 1 : num_threads;
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nthreads) if(nthreads > 1)
#endif
  for (int i = 0; i < static_cast<int> (fsas.size ()); i++) {
    for (StateIterator<VectorFst<LogArc> > siter (fsas [i]);
     !siter.Done (); siter.Next ()) {
      LogArc::StateId q = siter.Value ();
      for (MutableArcIterator<VectorFst<LogArc> > aiter (&fsas [i], q);
       !aiter.Done (); aiter.Next ()) {
        LogArc arc = aiter.Value ();

        arc.weight = (arc.ilabel >= 0 &&
                      static_cast<size_t> (arc.ilabel) < dense_model.size ())
          ? dense_model[arc.ilabel] : LogWeight::Zero ();
        if (penalize_em == true) {
          LabelData::const_iterator pit = penalties.find (arc.ilabel);
          if (pit != penalties.end ()) {
            const LabelDatum& ld = pit->second;
            double w;
            if (ld.lhs > 1 && ld.rhs > 1)
              w = kForbiddenPenalty;
            else
              w = ApplyAlignmentPenalty (
                arc.weight.Value (), ld, true, penalty_delete,
                penalty_insert, penalty_substitute);
            if (w == LogWeight::Zero ().Value () || !std::isfinite (w) ||
                w != w)
              w = kForbiddenPenalty;
            arc.weight = LogWeight (static_cast<float> (w));
          }
        }
        aiter.SetValue (arc);
      }
    }
  }

  total = LogWeight::Zero ();
  return change;
}


void M2MFstAligner::Sequences2FST (VectorFst<LogArc>* fst, int s1m, int s2m,
                                   vector<string>* seq1, vector<string>* seq2) {
  /*
    Build an FST that represents all possible alignments between seq1 and seq2,
    given the parameter values input by the user.  Here we encode the input and
    output labels, in fact creating a WFSA.  This simplifies the training
    process, but means that we can only easily compute a joint maximization.
    In practice joint maximization seems to give the best results anyway, so it
    probably doesn't matter.

    Note: this also performs the initizization routine.  It performs a UNIFORM
    initialization meaning that every non-null alignment sequence is eventually
    initialized to 1/Num(unique_alignments). It might be more appropriate to
    consider subsequence length here, but for now we stick to the m2m-aligner
    approach.

    TODO: Add an FST version and support for conditional maximization.  May be
    useful for languages like Japanese where there is a distinct imbalance in
    the seq1->seq2 length correspondences.
  */
  const vector<vector<string>> joined1 =
    join_subsequences (*seq1, s1m, seq1_sep);
  const vector<vector<string>> joined2 =
    join_subsequences (*seq2, s2m, seq2_sep);
  fst->ReserveStates ((seq1->size () + 1) * (seq2->size () + 1));
  int istate=0; int ostate=0;
  for (unsigned int i = 0; i <= seq1->size (); i++) {
    for (unsigned int j = 0; j <= seq2->size (); j++) {
      fst->AddState ();
      istate = i * (seq2->size () + 1) + j;

      //Epsilon arcs for seq1
      if (seq1_del == true)
        for (unsigned int l = 1; l <= s2m; l++) {
          if (j + l <= seq2->size ()) {
            int is = isyms->AddSymbol (
                       skip + s1s2_sep + joined2[j][l - 1]
                     );
            _compute_penalties (is, 1, l, true, false);
            ostate = i * (seq2->size () + 1) + (j + l);
            LogArc arc (is, is, kDeletionInitWeight, ostate);
            fst->AddArc (istate, arc);
          }
        }

      //Epsilon arcs for seq2
      if (seq2_del == true)
        for (unsigned int k = 1; k <= s1m; k++) {
          if (i + k <= seq1->size ()) {
            int is = isyms->AddSymbol (
                       joined1[i][k - 1] + s1s2_sep + skip
                     );
            _compute_penalties (is, k, 1, false, true);
            ostate = (i + k) * (seq2->size () + 1) + j;
            LogArc arc (is, is, kDeletionInitWeight, ostate);
            fst->AddArc (istate, arc);
          }
        }

      //All the other arcs
      for (unsigned int k = 1; k <= s1m; k++) {
        for (unsigned int l = 1; l <= s2m; l++) {
          if (i + k <= seq1->size () && j + l <= seq2->size ()) {
            //This says only 1-M and N-1 allowed, no M-N links!
            if (restrict == true && l > 1 && k > 1)
              continue;

            int is = isyms->AddSymbol (
                       joined1[i][k - 1] + s1s2_sep + joined2[j][l - 1]
                     );
            _compute_penalties (is, k, l, false, false);
            ostate = (i + k) * (seq2->size () + 1) + (j + l);
            LogArc arc (is, is, LogWeight::One ().Value () * (k + l), ostate);
            fst->AddArc (istate, arc);
            //During the initialization phase, just count non-eps transitions
            //We currently initialize to uniform probability so there is also
            // no need to tally anything here.
          }
        }
      }

    }
  }

  fst->SetStart (0);
  fst->SetFinal (
    ((seq1->size () + 1) * (seq2->size () + 1)) - 1, LogWeight::One ()
  );

  //Unless seq1_del==true && seq2_del==true we will have unconnected states
  // thus we need to run connect to clean out these states
  if (seq1_del == false || seq2_del == false)
    Connect (fst);

  if (fst->NumStates () == 0) {
    cerr << "Alignment failed: ";
    for (int a = 0; a < seq1->size (); a++)
      cerr << (*seq1)[a] << (a == seq1->size () - 1 ? "\n" : " ");
  }
}

void M2MFstAligner::Sequences2FST (VectorFst<LogArc>* fst,
                                   vector<string>* seq1, vector<string>* seq2) {

  int s1m = seq1_max;
  int s2m = seq2_max;
  Sequences2FST (fst, s1m, s2m, seq1, seq2);
  while (grow == true && fst->NumStates () == 0) {
    const bool can_grow1 = grow_max == 0 || s1m < static_cast<int> (grow_max);
    const bool can_grow2 = grow_max == 0 || s2m < static_cast<int> (grow_max);
    if (!can_grow1 && !can_grow2) {
      cerr << "Alignment failed: grow_max=" << grow_max
           << " reached without a valid path for '"
           << vec2str (*seq1, seq1_sep) << "' -> '"
           << vec2str (*seq2, seq2_sep) << "'" << endl;
      break;
    }
    fst->DeleteStates ();
    if (can_grow1 && (!can_grow2 || s1m <= s2m))
      s1m += 1;
    else
      s2m += 1;
    Sequences2FST (fst, s1m, s2m, seq1, seq2);
    if (fst->NumStates () > 0) {
      cerr << "Grew alignment maxima to seq1_max=" << s1m
           << ", seq2_max=" << s2m << " for '"
           << vec2str (*seq1, seq1_sep) << "' -> '"
           << vec2str (*seq2, seq2_sep) << "'" << endl;
    }
  }

  //Only add arcs that are in the FINAL fst to the model
  for (StateIterator<VectorFst<LogArc> > siter (*fst);
       !siter.Done (); siter.Next ()) {

    LogArc::StateId q = siter.Value ();
    for (ArcIterator<VectorFst<LogArc> > aiter (*fst, q);
         !aiter.Done (); aiter.Next ()) {
      const LogArc& arc = aiter.Value ();

      if (prev_alignment_model.find (arc.ilabel)
          == prev_alignment_model.end ()) {
        prev_alignment_model.insert (
          pair<LogArc::Label,LogWeight> (arc.ilabel, arc.weight)
        );

      } else {
        prev_alignment_model [arc.ilabel]
          = Plus (prev_alignment_model [arc.ilabel], arc.weight);
      }
      total = Plus (total, arc.weight);
    }
  }

  return;
}

void M2MFstAligner::Sequences2FSTNoInit (VectorFst<LogArc>* fst,
                                         vector<string>* seq1,
                                         vector<string>* seq2) {
  /*
    Build an FST that represents all possible alignments between seq1 and
    seq2, given the parameter values input by the user.  Here we encode the
    input and output labels, in fact creating a WFSA.  This simplifies the
    training process, but means that we can only easily compute a joint
    maximization.  In practice joint maximization seems to give the best
    results anyway, so it probably doesn't matter.
  */
  auto resolve_unit = [&] (const string& unit, int lhs, int rhs,
                           bool lhsE, bool rhsE) -> LogArc::Label {
    LogArc::Label label = isyms->Find (unit);
    if (label == -1) {
      if (!unknown_floor)
        throw runtime_error ("Unknown alignment unit '" + unit +
                             "' (use --unknown_policy=floor to assign a "
                             "fallback weight).");
      label = isyms->AddSymbol (unit);
    }
    if (alignment_model.find (label) == alignment_model.end ()) {
      if (!unknown_floor)
        throw runtime_error ("Alignment unit '" + unit +
                             "' has no model weight (use "
                             "--unknown_policy=floor to assign a fallback "
                             "weight).");
      alignment_model[label] =
        LogWeight (static_cast<float> (unknown_weight));
    }
    _compute_penalties (label, lhs, rhs, lhsE, rhsE);
    return label;
  };

  const vector<vector<string>> joined1 =
    join_subsequences (*seq1, seq1_max, seq1_sep);
  const vector<vector<string>> joined2 =
    join_subsequences (*seq2, seq2_max, seq2_sep);
  fst->ReserveStates ((seq1->size () + 1) * (seq2->size () + 1));
  int istate=0; int ostate=0;
  for (unsigned int i = 0; i <= seq1->size (); i++) {
    for (unsigned int j = 0; j <= seq2->size (); j++) {
      fst->AddState ();
      istate = i * (seq2->size () + 1) + j;

      //Epsilon arcs for seq1
      if (seq1_del == true)
        for (unsigned int l = 1; l <= seq2_max; l++) {
          if (j+l <= seq2->size ()) {
            string unit = skip + s1s2_sep + joined2[j][l - 1];
            LogArc::Label is = resolve_unit (unit, 1, l, true, false);
            ostate = i * (seq2->size () + 1) + (j + l);
            LogArc arc (is, is, alignment_model [is], ostate);
            fst->AddArc (istate, arc);
          }
        }

      //Epsilon arcs for seq2
      if (seq2_del == true)
        for (unsigned int k = 1; k <= seq1_max; k++) {
          if (i + k <= seq1->size ()) {
            string unit = joined1[i][k - 1] + s1s2_sep + skip;
            LogArc::Label is = resolve_unit (unit, k, 1, false, true);
            ostate = (i + k) * (seq2->size () + 1) + j;
            LogArc arc (is, is, alignment_model [is], ostate);
            fst->AddArc (istate, arc);
          }
        }

      //All the other arcs
      for (unsigned int k = 1; k <= seq1_max; k++) {
        for (unsigned int l = 1; l <= seq2_max; l++) {
          if (i + k <= seq1->size () && j + l <= seq2->size ()) {
            if (restrict == true && l > 1 && k > 1)
              continue;
            string unit = joined1[i][k - 1] + s1s2_sep + joined2[j][l - 1];
            LogArc::Label is = resolve_unit (unit, k, l, false, false);
            ostate = (i + k) * (seq2->size () + 1) + (j + l);
            LogArc arc (is, is, alignment_model [is], ostate);
            fst->AddArc (istate, arc);
          }
        }
      }
    }
  }

  fst->SetStart (0);
  fst->SetFinal (((seq1->size () + 1) * (seq2->size () + 1)) - 1,
                 LogWeight::One ());
  //Unless seq1_del==true && seq2_del==true we will have unconnected states
  // thus we need to run connect to clean out these states
  if (seq1_del == false || seq2_del == false)
    Connect (fst);

  return;
}

//Build the composed alignment FST and add it to the list of training data
void M2MFstAligner::entry2alignfst (vector<string> seq1, vector<string> seq2,
                                    double weight) {
  VectorFst<LogArc> fst;
  Sequences2FST (&fst, &seq1, &seq2);
  fsas.push_back (fst);
  entry_weights.push_back (weight);

  return;
}

void M2MFstAligner::entry2alignfstnoinit (vector<string> seq1,
                                          vector<string> seq2,
                                          int nbest, string lattice,
                                          double weight) {
  /*
    There is a pre-trained alignment model, so just use the model
    parameters to weight the alignment arcs. This could probably be
    merged with "entry2alignfst()", but we'll leave it for now.
  */
  VectorFst<LogArc> fst;
  Sequences2FSTNoInit (&fst, &seq1, &seq2);
  fsas.push_back (fst);
  entry_weights.push_back (weight);

  return;
}

void M2MFstAligner::_compute_penalties (LogArc::Label label, int lhs,
                                        int rhs, bool lhsE, bool rhsE) {
  /*
    Precompute exponential penalties for all possible alignment units.
  */

  LabelDatum ld;
  ld.lhs  = lhs;   ld.rhs = rhs;
  ld.lhsE = lhsE; ld.rhsE = rhsE;

  ld.max  = max (lhs, rhs);
  ld.tot  = lhs + rhs;

  penalties.insert (LabelData::value_type (label, ld));

  return;
}

