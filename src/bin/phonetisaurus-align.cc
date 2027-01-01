/*
 phonetisaurus-align.cc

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
#include <include/M2MFstAligner.h>
#include <include/LatticePruner.h>
#include <include/util.h>
#include <include/PhonetisaurusRex.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace fst;


namespace {
struct InputEntry {
  string key;
  vector<string> seq1;
  vector<string> seq2;
  double weight;
  size_t line_number;
};

double parse_entry_weight (const string& text) {
  size_t consumed = 0;
  double weight = 0.0;
  try {
    weight = std::stod (text, &consumed);
  } catch (const exception&) {
    throw runtime_error ("invalid weight '" + text +
                         "' (expected a finite number > 0)");
  }
  if (consumed != text.size () || !std::isfinite (weight) || weight <= 0.0)
    throw runtime_error ("invalid weight '" + text +
                         "' (expected a finite number > 0)");
  return weight;
}
}

int load_input_file (M2MFstAligner* aligner, string input_file,
             string delim, string s1_char_delim,
             string s2_char_delim, bool load_model=false,
             bool normalize_pronunciations=false) {
  ifstream infile (input_file.c_str ());
  string line;
  size_t line_number = 0;
  cerr << "Loading input file: " << input_file << endl;

  if (!infile.is_open ()) {
    cerr << "Failed to open input file: " << input_file << endl;
    return -1;
  }

  vector<InputEntry> entries;
  while (getline (infile, line)) {
    ++line_number;
    if (line_number == 1 && line.size () >= 3 &&
        static_cast<unsigned char> (line[0]) == 0xEF &&
        static_cast<unsigned char> (line[1]) == 0xBB &&
        static_cast<unsigned char> (line[2]) == 0xBF)
      line.erase (0, 3);
    if (!line.empty () && line.back () == '\r')
      line.pop_back ();

    bool only_whitespace = true;
    for (char c : line) {
      if (!std::isspace (static_cast<unsigned char> (c))) {
        only_whitespace = false;
        break;
      }
    }
    if (line.empty () || only_whitespace)
      continue;

    try {
      vector<string> tokens = tokenize_utf8_string (&line, &delim);
      if (tokens.size () != 2 && tokens.size () != 3) {
        cerr << input_file << ":" << line_number
             << ": expected 2 or 3 columns, got " << tokens.size ()
             << endl;
        return -1;
      }
      if (tokens[0].empty () || tokens[1].empty ()) {
        cerr << input_file << ":" << line_number
             << ": both columns must be non-empty" << endl;
        return -1;
      }

      vector<string> seq1 = tokenize_utf8_string (&tokens[0],
                            &s1_char_delim);
      vector<string> seq2 = tokenize_utf8_string (&tokens[1],
                            &s2_char_delim);
      if (seq1.empty () || seq2.empty ()) {
        cerr << input_file << ":" << line_number
             << ": tokenization produced an empty sequence" << endl;
        return -1;
      }
      double weight = tokens.size () == 3
        ? parse_entry_weight (tokens[2]) : 1.0;
      entries.push_back ({tokens[0], seq1, seq2, weight, line_number});
    } catch (const exception& e) {
      cerr << input_file << ":" << line_number << ": " << e.what ()
           << endl;
      return -1;
    }
  }

  if (infile.bad ()) {
    cerr << "Error reading input file: " << input_file << endl;
    return -1;
  }
  infile.close ();

  if (normalize_pronunciations) {
    unordered_map<string, double> word_weights;
    for (const InputEntry& entry : entries)
      word_weights[entry.key] += entry.weight;
    for (InputEntry& entry : entries) {
      double total = word_weights[entry.key];
      if (total > 0.0)
        entry.weight /= total;
    }
  }

  aligner->fsas.reserve (aligner->fsas.size () + entries.size ());
  aligner->entry_weights.reserve (
    aligner->entry_weights.size () + entries.size ());
  for (const InputEntry& entry : entries) {
    try {
      if (load_model == false)
        aligner->entry2alignfst (entry.seq1, entry.seq2, entry.weight);
      else
        aligner->entry2alignfstnoinit (entry.seq1, entry.seq2, 1, entry.key,
                                       entry.weight);
    } catch (const exception& e) {
      cerr << input_file << ":" << entry.line_number << ": " << e.what ()
           << endl;
      return -1;
    }
  }
  return static_cast<int> (entries.size ());
}

void write_alignments (M2MFstAligner* aligner, string ofile_name,
               StdArc::Weight threshold, int nbest, bool fb,
               bool penalize, int path_beam) {
  /*
     Write the raw alignments to a file in text-based corpus format.

     NOTE: Although N-best and other pruning strategies are supported,
           the final format is that of a standard text corpus.  All relative
       token and pronunciation scores will be stripped.  In general
       this means that, unless you are very lucky with your combined
       pruning strategy the un-ranked N-best hypotheses will result in a
       lower-quality joint N-gram model.

       This approach is best used with simple 1-best.
  */

  if (nbest < 1)
    throw runtime_error ("--nbest must be at least 1");

  //Build us a lattice pruner
  LatticePruner pruner (aligner->penalties, threshold, nbest, fb, penalize,
                        aligner->penalty_delete, aligner->penalty_insert,
                        aligner->penalty_substitute);

  ofstream ofile (ofile_name.c_str ());
  if (!ofile.is_open ())
    throw runtime_error ("Failed to open output file: " + ofile_name);

  const size_t nfsts = aligner->fsas.size ();
  vector<string> results (nfsts);
  vector<string> errors (nfsts);
  int nthreads = aligner->num_threads < 1 ? 1 : aligner->num_threads;
#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, 16) num_threads(nthreads) if(nthreads > 1)
#endif
  for (int ii = 0; ii < static_cast<int> (nfsts); ii++) {
    const unsigned int i = static_cast<unsigned int> (ii);
    //Map to Tropical semiring
    VectorFst<StdArc> tfst;
    ArcMap (aligner->fsas.at (i), &tfst, LogToStdMapper ());
    pruner.prune_fst (&tfst);
    RmEpsilon (&tfst);
    //Skip empty results.  This should only happen
    // in the following situations:
    //  1. seq1_del=false && len(seq1)<len(seq2)
    //  2. seq2_del=false && len(seq1)>len(seq2)
    //In both 1.and 2. the issue is that we need to
    // insert a 'skip' in order to guarantee at least
    // one valid alignment path through seq1*seq2, but
    // user params didn't allow us to.
    //Probably better to insert these where necessary
    // during initialization, regardless of user prefs.
    if (tfst.NumStates () > 0) {
      StdArc::Weight weight_threshold = StdArc::Weight::Zero ();
      StdArc::StateId state_threshold = kNoStateId;
      AnyArcFilter<StdArc> arc_filter;
      vector<StdArc::Weight> distance;
      VectorFst<StdArc> ofst;

      AutoQueue<StdArc::StateId> state_queue (tfst, &distance, arc_filter);
      IdentityPathFilter<StdArc> path_filter;

      ShortestPathOptions<StdArc, AutoQueue<StdArc::StateId>,
              AnyArcFilter<StdArc> >
    opts (&state_queue, arc_filter, nbest, false, false,
          kDelta, false, weight_threshold,
          state_threshold);
      ShortestPathSpecialized (tfst, &ofst, &distance,
                   &path_filter, path_beam, opts);
      for (size_t p = 0; p < path_filter.ordered_paths.size () &&
                         errors[ii].empty (); p++) {
        const vector<int>& path = path_filter.ordered_paths[p];
        for (size_t j = 0; j < path.size (); j++) {
          string token = aligner->isyms->Find (path [j]);
          if (token == "") {
            errors[ii] = "Failed to map output label to symbol";
            break;
          }
          results[ii] += token;
          if (j < path.size () - 1)
            results[ii] += ' ';
        }
        if (errors[ii].empty ())
          results[ii] += '\n';
      }
    }
  }

  for (size_t i = 0; i < nfsts; i++) {
    if (!errors[i].empty ())
      throw runtime_error (errors[i]);
    ofile << results[i];
  }
  if (!ofile.good ())
    throw runtime_error ("Error writing output file: " + ofile_name);
  ofile.close ();
  return;
}

void compileNBestFarArchive (M2MFstAligner* aligner,
                 vector<VectorFst<LogArc> > *fsts,
                 string far_name, StdArc::Weight threshold,
                 int nbest, bool fb, bool penalize) {
  /*
    Generic method for compiling an FstARchive from a vector of FST lattices.
    The 'nbest' and 'threshold' parameters may be used to heuristically prune
    the individual input lattices.

    TODO: Forward-Backward pruning for the lattices for one last variation.
  */

  //Book-keeping stuff
  string key_prefix = "";
  string key_suffix = "";
  string key        = "";
  char   keybuf[32];
  int32_t  generate_keys = 7; //Suitable for up to several million lattices
  bool   set_syms = false; //Have we set the isyms successfully yet??
  //Build us a FarWriter to compile the archive
  unique_ptr<FarWriter<StdArc>> far_writer (
    FarWriter<StdArc>::Create (far_name));
  if (far_writer == nullptr)
    throw runtime_error ("Failed to create FAR archive: " + far_name);
  //Build us a lattice pruner
  LatticePruner pruner (aligner->penalties, threshold, nbest, fb, penalize,
                        aligner->penalty_delete, aligner->penalty_insert,
                        aligner->penalty_substitute);

  auto build_fst = [&] (size_t i) -> unique_ptr<VectorFst<StdArc>> {
    //Maybe the alignment params did not permit any
    // valid alignment.  If so, do not bother with additional
    // post-processing, don't add to the archive, do not pass go!
    if (fsts->at (i).NumStates () == 0)
      return nullptr;

    //Map to the Tropical semiring
    VectorFst<StdArc> tfst;
    ArcMap (fsts->at (i), &tfst, LogToStdMapper ());
    pruner.prune_fst (&tfst);

    //Map back to the Log semiring
    VectorFst<LogArc> lfst;
    ArcMap (tfst, &lfst, StdToLogMapper ());

    //Perform posterior normalization of the N-best lattice by pushing weights
    //  in the log semiring and then removing the final weight.
    //When N=1, this will also have the effect of removing all weights.
    //  The .far result here will be identical to the non-lattice 'write_alignments()'.
    VectorFst<LogArc> pfst;
    Push<LogArc, REWEIGHT_TO_FINAL> (lfst, &pfst, kPushWeights);
    for (StateIterator<VectorFst<LogArc> > siter (pfst);
     !siter.Done (); siter.Next ()) {
      size_t v = siter.Value ();
      if (pfst.Final (v) != LogArc::Weight::Zero ()) {
        pfst.SetFinal (v, LogArc::Weight::One ());
      }
    }

    //Maybe we pruned everything.  If so, don't add this to the archive
    // as the empty fst will cause ngramcount to fail.
    if (pfst.NumStates () == 0)
      return nullptr;

    //Finally map back to the Tropical semiring for the last time
    unique_ptr<VectorFst<StdArc>> ffst (new VectorFst<StdArc> ());
    ArcMap (pfst, ffst.get (), LogToStdMapper ());
    return ffst;
  };

  auto write_fst = [&] (size_t i, unique_ptr<VectorFst<StdArc>> ffst) {
    if (!ffst)
      return;
    if (set_syms == false) {
      ffst->SetInputSymbols (aligner->isyms);
      ffst->SetOutputSymbols (aligner->isyms);
      set_syms = true;
    }
    snprintf (keybuf, sizeof (keybuf), "%0*d", generate_keys,
              static_cast<int> (i + 1));
    key = keybuf;
    far_writer->Add (key_prefix + key + key_suffix, *ffst);
  };

  const size_t total = fsts->size ();
  const int nthreads = aligner->num_threads < 1 ? 1 : aligner->num_threads;
  if (nthreads <= 1) {
    for (size_t i = 0; i < total; i++)
      write_fst (i, build_fst (i));
  } else {
    const size_t chunk_size = 256;
    for (size_t begin = 0; begin < total; begin += chunk_size) {
      const size_t end = std::min (total, begin + chunk_size);
      const size_t count = end - begin;
      vector<unique_ptr<VectorFst<StdArc>>> outputs (count);
      #ifdef _OPENMP
      #pragma omp parallel for schedule(dynamic, 4) num_threads(nthreads)
      #endif
      for (int j = 0; j < static_cast<int> (count); j++)
        outputs[j] = build_fst (begin + static_cast<size_t> (j));
      for (size_t j = 0; j < count; j++)
        write_fst (begin + j, std::move (outputs[j]));
    }
  }
  return;
}

DEFINE_bool (seq1_del, true, "Allow deletions in sequence one." );
DEFINE_bool (seq2_del, true, "Allow deletions in sequence two." );
DEFINE_bool (penalize, true, "Penalize scores." );
DEFINE_bool (penalize_em, false, "Penalize links during EM training." );
DEFINE_bool (load_model, false, "Load a pre-trained model for use." );
DEFINE_bool (lattice, false, "Write out the alignment lattices as an fst archive (.far)." );
DEFINE_bool (restrict, true, "Restrict links to M-1, 1-N during initialization." );
DEFINE_bool (mbr, false, "Use the LMBR decoder (not yet implemented)." );
DEFINE_bool (fb, false, "Use forward-backward pruning for the alignment lattices." );
DEFINE_bool (grow, false, "Grow lattices restrictions for words that cannot be aligned.");
DEFINE_int32 (seq1_max, 2, "Maximum subsequence length for sequence one." );
DEFINE_int32 (seq2_max, 2, "Maximum subsequence length for sequence two." );
DEFINE_int32 (iter, 11, "Maximum number of EM iterations to perform." );
DEFINE_int32 (nbest, 1, "Output the N-best alignments given the model." );
DEFINE_string (input, "", "Two-column input file to align." );
DEFINE_string (seq1_sep, "|", "Multi-token separator for input tokens." );
DEFINE_string (seq2_sep, "|", "Multi-token separator for output tokens." );
DEFINE_string (s1s2_sep, "}", "Token used to separate input-output subsequences in the g2p model." );
DEFINE_string (delim, "\t", "Delimiter separating entry one and entry two in the input file." );
DEFINE_string (eps, "<eps>", "Epsilon symbol." );
DEFINE_string (skip, "_", "Skip token used to represent null transitions.  Distinct from epsilon." );
DEFINE_string (ofile, "", "Output file to write the aligned dictionary to." );
DEFINE_string (s1_char_delim, "",  "Sequence one input delimeter." );
DEFINE_string (s2_char_delim, " ",  "Sequence two input delimeter." );
DEFINE_string (model_file, "", "FST-format alignment model to load." );
DEFINE_string (write_model, "", "Write out the alignment model in OpenFst format to filename." );
DEFINE_double (thresh, 1e-10, "Log-likelihood convergence threshold for EM training. Set <= 0 to disable early stopping." );
DEFINE_double (pthresh, 0.0, "Pruning threshold. Use a positive value to prune unlikely N-best candidates; values <= 0 disable pruning." );
DEFINE_int32 (path_beam, 10000, "Beam size (maximum path expansions per state) for N-best path extraction.");
DEFINE_string (unknown_policy, "error", "Policy for unseen alignment units when loading a model: error or floor.");
DEFINE_double (unknown_weight, 10.0, "Log-domain cost assigned to unseen alignment units when --unknown_policy=floor.");
DEFINE_double (smooth, 0.0, "Additive smoothing pseudo-count for the alignment model. 0 disables smoothing.");
DEFINE_bool (normalize_pronunciations, false, "Normalize entry weights by word so each word has total weight 1.");
DEFINE_double (penalty_delete, 0.0, "Extra log-domain cost for deletion arcs during pruning (and EM when --penalize_em=true).");
DEFINE_double (penalty_insert, 0.0, "Extra log-domain cost for insertion arcs during pruning (and EM when --penalize_em=true).");
DEFINE_double (penalty_substitute, 0.0, "Extra log-domain cost for substitution arcs during pruning (and EM when --penalize_em=true).");
DEFINE_int32 (grow_max, 10, "Maximum subsequence length when --grow=true (0 means unlimited).");
DEFINE_int32 (threads, 1, "Number of parallel threads for EM, pruning and alignment output (OpenMP). 0 uses all available cores.");

int main( int argc, char* argv[] ){
  cerr << "GitRevision: " << GIT_REVISION << endl;
  string usage = "phonetisaurus-align --input=dictionary --ofile=corpus.\n\n Usage: ";
  set_new_handler (FailedNewHandler);
  PhonetisaurusSetFlags (usage.c_str(), &argc, &argv, false);

  try {
    if (FST_FLAGS_input.empty ())
      throw runtime_error ("--input is required");
    if (FST_FLAGS_ofile.empty ())
      throw runtime_error ("--ofile is required");
    if (FST_FLAGS_seq1_max < 1 || FST_FLAGS_seq2_max < 1)
      throw runtime_error ("--seq1_max and --seq2_max must be at least 1");
    if (FST_FLAGS_iter < 1)
      throw runtime_error ("--iter must be at least 1");
    if (FST_FLAGS_nbest < 1)
      throw runtime_error ("--nbest must be at least 1");
    if (FST_FLAGS_path_beam < 1)
      throw runtime_error ("--path_beam must be at least 1");
    if (FST_FLAGS_unknown_policy != "error" &&
        FST_FLAGS_unknown_policy != "floor")
      throw runtime_error ("--unknown_policy must be 'error' or 'floor'");
    if (FST_FLAGS_unknown_weight < 0.0)
      throw runtime_error ("--unknown_weight must be non-negative");
    if (FST_FLAGS_smooth < 0.0)
      throw runtime_error ("--smooth must be non-negative");
    if (FST_FLAGS_penalty_delete < 0.0 ||
        FST_FLAGS_penalty_insert < 0.0 ||
        FST_FLAGS_penalty_substitute < 0.0)
      throw runtime_error ("penalty costs must be non-negative");
    if (FST_FLAGS_grow_max < 0)
      throw runtime_error ("--grow_max must be non-negative");
    if (FST_FLAGS_threads < 0)
      throw runtime_error ("--threads must be non-negative");
#ifdef _OPENMP
    if (FST_FLAGS_threads == 0)
      FST_FLAGS_threads = omp_get_num_procs ();
#else
    if (FST_FLAGS_threads != 1)
      cerr << "Warning: OpenMP not enabled; forcing --threads=1." << endl;
    FST_FLAGS_threads = 1;
#endif
    if (FST_FLAGS_grow &&
        FST_FLAGS_grow_max > 0 &&
        FST_FLAGS_grow_max < std::max (FST_FLAGS_seq1_max,
                                       FST_FLAGS_seq2_max))
      throw runtime_error ("--grow_max must be at least max(--seq1_max, --seq2_max)");

    bool unknown_floor = FST_FLAGS_unknown_policy == "floor";
    unique_ptr<M2MFstAligner> aligner;
    if (FST_FLAGS_load_model) {
      aligner.reset (new M2MFstAligner (
          FST_FLAGS_model_file, FST_FLAGS_penalize,
          FST_FLAGS_penalize_em, FST_FLAGS_restrict,
          unknown_floor, FST_FLAGS_unknown_weight));
    } else {
      aligner.reset (new M2MFstAligner (
          FST_FLAGS_seq1_del, FST_FLAGS_seq2_del,
          FST_FLAGS_seq1_max, FST_FLAGS_seq2_max,
          FST_FLAGS_seq1_sep, FST_FLAGS_seq2_sep,
          FST_FLAGS_s1s2_sep, FST_FLAGS_eps, FST_FLAGS_skip,
          FST_FLAGS_penalize, FST_FLAGS_penalize_em,
          FST_FLAGS_restrict, FST_FLAGS_grow));
    }

    aligner->smoothing = FST_FLAGS_smooth;
    aligner->penalty_delete = FST_FLAGS_penalty_delete;
    aligner->penalty_insert = FST_FLAGS_penalty_insert;
    aligner->penalty_substitute = FST_FLAGS_penalty_substitute;
    aligner->grow_max = static_cast<unsigned int> (FST_FLAGS_grow_max);
    aligner->num_threads = FST_FLAGS_threads;

    int loaded = load_input_file (aligner.get (), FST_FLAGS_input,
                   FST_FLAGS_delim, FST_FLAGS_s1_char_delim,
                   FST_FLAGS_s2_char_delim, FST_FLAGS_load_model,
                   FST_FLAGS_normalize_pronunciations);
    if (loaded < 0)
      return 1;
    if (loaded == 0)
      throw runtime_error ("Input file contains no valid entries: " +
                           FST_FLAGS_input);

    if (!FST_FLAGS_load_model) {
      cerr << "Starting EM..." << endl;
      aligner->maximization (false);
      cerr << "Finished first iter..." << endl;
      int iterations_run = 0;
      for (int i = 1; i <= FST_FLAGS_iter; i++) {
        aligner->expectation ();
        float change = aligner->maximization (false);
        cerr << "Iteration: " << i
             << (i > 1 ? " LogLikChange: " : " LogLikChange: (first) ")
             << change << endl;
        iterations_run = i;
        if (i > 1 && FST_FLAGS_thresh > 0.0 &&
            change < FST_FLAGS_thresh) {
          cerr << "Converged after iteration " << i << endl;
          break;
        }
      }
      cerr << "Last iteration: " << iterations_run << endl;
      aligner->expectation ();
      aligner->maximization (true);
    }

    TropicalWeight pthresh = FST_FLAGS_pthresh > 0.0
      ? TropicalWeight (static_cast<float> (FST_FLAGS_pthresh))
      : TropicalWeight::Zero ();

    if (FST_FLAGS_write_model.compare ("") != 0) {
      cerr << "Writing alignment model in OpenFst format to file: "
       << FST_FLAGS_write_model << endl;
      aligner->write_model (FST_FLAGS_write_model);
    }

    if (FST_FLAGS_lattice == true)
      compileNBestFarArchive (aligner.get (), &aligner->fsas,
                  FST_FLAGS_ofile, pthresh,
                  FST_FLAGS_nbest, FST_FLAGS_fb, FST_FLAGS_penalize);
    else
      write_alignments (aligner.get (), FST_FLAGS_ofile, pthresh,
                FST_FLAGS_nbest, FST_FLAGS_fb, FST_FLAGS_penalize,
                FST_FLAGS_path_beam);
  } catch (const exception& e) {
    cerr << "Error: " << e.what () << endl;
    return 1;
  }

  return 0;
}
