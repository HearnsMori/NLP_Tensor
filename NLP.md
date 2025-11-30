# Text Summarization Script using PyTeaser

This project provides a simple and efficient text summarization tool using the
**PyTeaser** library — a Python implementation of the TextTeaser algorithm.
The script demonstrates how to generate one-sentence and multi-sentence summaries
from any given text and title.

---

## Features

- Summarizes long text into concise key sentences  
- Produces:
  - **One-sentence summary**
  - **Two-sentence summary**
- Accepts any user-defined title and article text  
- Clean and readable Python 3 code  
- Works directly from the command line  

---

## Installation

Before running the script, install the required dependencies:

```bash
pip install -r requirements.txt
python pyteaser_summarizer.py
```

## Output Example

************************* ONE SENTENCE SUMMARY *************************
The contribution of cloud computing and mobile computing technologies lead to the newly emerging mobile cloud computing paradigm.

************************* TWO SENTENCE SUMMARY *************************
['The contribution of cloud computing and mobile computing technologies lead to the newly emerging mobile cloud computing paradigm.',
 'Three major approaches have been proposed for mobile cloud applications...']
