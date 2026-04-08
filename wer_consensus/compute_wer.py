import csv
import re
import difflib
import collections
from string import punctuation

# Use raw jiwer for final WER if installed
try:
    import jiwer
except ImportError:
    import os
    os.system('pip install jiwer')
    import jiwer

CSV_PATH = "Question 4/transcriptions.csv"

def normalize_text(text):
    # Strip punctuations completely, convert to lower (though hindi has no case)
    # Also remove extra spacing
    # Common punctuations including hindi danda and english standard
    text = re.sub(r'[!@#$%^&*(),.?":{}|<>।\-—_]', ' ', text)
    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def compute_wer(ref, hyp):
    if not ref and not hyp:
        return 0.0
    if not ref:
        return 1.0 # 100% error if inserted all
    return jiwer.wer(ref, hyp)

def build_consensus(human_ref, models):
    """
    human_ref: string
    models: list of strings (the 6 model outputs)
    Returns a new consensus string.
    """
    h_words = human_ref.split()
    N = len(h_words)
    
    # B[i] stores candidates for h_words[i] (replacements or exact matches)
    B = [[] for _ in range(N)]
    # I[i] stores candidates inserted BEFORE h_words[i]. I[N] is after the last word.
    I = [[] for _ in range(N + 1)]
    
    for m in models:
        m_words = m.split()
        sm = difflib.SequenceMatcher(None, h_words, m_words)
        
        # We track insertions relative to the Human sequence
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == 'equal':
                for k in range(i2 - i1):
                    B[i1 + k].append(m_words[j1 + k])
            elif tag == 'replace':
                # We align sequentially. If 1 replaces 1, straight map.
                # If N replaces M, it's fuzzy. We do a naive fallback: 
                # pad or truncate replacements to fit the B slot, put extras in I
                # Just for simplicity, we map j1 to i1, j1+1 to i1+1 etc.
                for k in range(i2 - i1):
                    if j1 + k < j2:
                        B[i1 + k].append(m_words[j1 + k])
                    else:
                        B[i1 + k].append(None) # deletion by model
                # If model had more words than human in this replace block, put them in I
                # after the last replaced word
                if (j2 - j1) > (i2 - i1):
                    extra_words = tuple(m_words[(j1 + (i2 - i1)) : j2])
                    I[i2].append(extra_words)
            elif tag == 'delete':
                for k in range(i2 - i1):
                    B[i1 + k].append(None) # Model deleted this human word
            elif tag == 'insert':
                inserted_words = tuple(m_words[j1:j2])
                I[i1].append(inserted_words)
                
    # Now build consensus
    consensus = []
    
    # helper to find majority
    def get_majority(candidates, threshold=3):
        if not candidates:
            return None
        c = collections.Counter(candidates)
        most_common, count = c.most_common(1)[0]
        if count >= threshold:
            return most_common
        return None

    for i in range(N + 1):
        # 1. Resolve insertions at I[i]
        # models that didn't insert anything implicitly voted for 'no insertion' (None)
        # So we pad the candidates with None up to 6 votes
        ins_cands = I[i]
        ins_cands.extend([None] * (len(models) - len(ins_cands)))
        maj_ins = get_majority(ins_cands, threshold=3)
        if maj_ins is not None:
            consensus.extend(maj_ins) # maj_ins is a tuple of words
            
        # 2. Resolve Backbone B[i] if not at the very end
        if i < N:
            h_word = h_words[i]
            b_cands = B[i]
            # If 3 or more models agree on a word (or None for deletion), override Human
            maj_b = get_majority(b_cands, threshold=3)
            if maj_b is not None:
                # overriding or keeping the same
                if maj_b != None:
                    consensus.append(maj_b)
            else:
                # Trust human if models are split or no strong consensus
                consensus.append(h_word)
                
    return " ".join(consensus)


def main():
    rows = []
    with open(CSV_PATH, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if not any(row): continue
            rows.append(row)
            
    # Columns: 0: URL, 1: Human, 2: Model H, 3: Model i, 4: Model k, 5: Model l, 6: Model m, 7: Model n
    
    model_wers_orig = [0.0] * 6
    model_wers_cons = [0.0] * 6
    total_words_orig = 0
    total_words_cons = 0
    
    results_debug = []
    
    model_errors_orig = [0]*6
    model_errors_cons = [0]*6

    for r in rows:
        raw_human = r[1]
        raw_models = r[2:8]
        
        # normalize
        hum = normalize_text(raw_human)
        mods = [normalize_text(m) for m in raw_models]
        
        # Get consensus
        cons = build_consensus(hum, mods)
        
        # Compute lengths
        len_orig = len(hum.split())
        len_cons = len(cons.split())
        total_words_orig += len_orig
        total_words_cons += len_cons
        
        results_debug.append({"human": hum, "consensus": cons})
        
        for idx, m in enumerate(mods):
            # Jiwer API
            m_words = m.split()
            h_words = hum.split()
            c_words = cons.split()
            
            ref_orig_measures = jiwer.process_words(hum, m)
            ref_cons_measures = jiwer.process_words(cons, m)
            
            model_errors_orig[idx] += ref_orig_measures.substitutions + ref_orig_measures.deletions + ref_orig_measures.insertions
            model_errors_cons[idx] += ref_cons_measures.substitutions + ref_cons_measures.deletions + ref_cons_measures.insertions

    print("=== Original WER (Against Human Ref) ===")
    for i in range(6):
        wer = (model_errors_orig[i] / total_words_orig) * 100
        print(f"Model {chr(72+i) if i==0 else chr(105+i-1)}: {wer:.2f}%")
        
    print("\n=== Refined WER (Against Consensus Lattice Ref) ===")
    for i in range(6):
        wer = (model_errors_cons[i] / total_words_cons) * 100
        print(f"Model {chr(72+i) if i==0 else chr(105+i-1)}: {wer:.2f}%")

if __name__ == "__main__":
    main()
