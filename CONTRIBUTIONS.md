# Contribution record

## Shazid Afnaan - evaluation, robustness and responsible use

The code marked `[Shazid contribution]` adds a distinct extension to the shared
NLP project:

- made `src/evaluate.py` portable by removing machine-specific paths and fixing
  the default artifact naming;
- added `src/audit.py`, which evaluates the sealed test set overall and by
  product category and review length, then exports misclassified reviews for
  qualitative error analysis;
- added a responsible-use disclosure to the Streamlit interface so users know
  that neutral, mixed, sarcastic and out-of-domain inputs are limitations;
- corrected the README sequence length to match the trained model configuration
  and documented how to reproduce the audit.

To preserve Git evidence, commit these changes from Shazid's own GitHub account
and use a descriptive commit message such as:

`Add portable evaluation and sentiment robustness audit`
