# Install dependencies:
# pip install sumy
# pip install gensim

from gensim.summarization import summarize as gensim_summary

from sumy.parsers.plaintext import PlaintextParser
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.summarizers.luhn import LuhnSummarizer
from sumy.nlp.stemmers import Stemmer
from sumy.utils import get_stop_words
from sumy.nlp.tokenizers import Tokenizer as SumyTokenizer

from pytldr.nlp.tokenizer import Tokenizer as TLDRTokenizer
from pytldr.summarize.textrank import TextRankSummarizer
from pytldr.summarize.lsa import LsaSummarizer as TLDRLsa
from pytldr.summarize.lsa import LsaOzsoy, LsaSteinberger


LANG = "english"
OUTPUT_SENTENCES = 2

text = (
    "The contribution of cloud computing and mobile computing technologies "
    "lead to the newly emerging mobile cloud computing paradigm. Three major "
    "approaches have been proposed for mobile cloud applications: 1) extending "
    "the access to cloud services to mobile devices; 2) enabling mobile devices "
    "to work collaboratively as cloud resource providers; 3) augmenting the "
    "execution of mobile applications on portable devices using cloud resources. "
    "In this paper, we focus on the third approach in supporting mobile data "
    "stream applications. More specifically, we study how to optimize the "
    "computation partitioning of a data stream application between mobile and "
    "cloud to achieve maximum speed/throughput in processing the streaming data. "
    "To the best of our knowledge, it is the first work to study the partitioning "
    "problem for mobile data stream applications, where the optimization is placed "
    "on achieving high throughput of processing the streaming data rather than "
    "minimizing the makespan of executions as in other applications. We first "
    "propose a framework to provide runtime support for the dynamic computation "
    "partitioning and execution of the application. Different from existing works, "
    "the framework not only allows the dynamic partitioning for a single user but "
    "also supports the sharing of computation instances among multiple users in the "
    "cloud to achieve efficient utilization of the underlying cloud resources. "
    "Meanwhile, the framework has better scalability because it is designed on the "
    "elastic cloud fabrics. Based on the framework, we design a genetic algorithm "
    "for optimal computation partition. Both numerical evaluation and real world "
    "experiment have been performed, and the results show that the partitioned "
    "application can achieve at least two times better performance in terms of "
    "throughput than the application without partitioning."
)

parser = PlaintextParser.from_string(text, SumyTokenizer(LANG))
stemmer = Stemmer(LANG)


# ======================================================
#                     SUMMARIZERS
# ======================================================

def run_lexrank():
    print("\n" + "*" * 30 + " LEXRANK SUMMARY " + "*" * 30)
    summarizer = LexRankSummarizer(stemmer)
    summarizer.stop_words = get_stop_words(LANG)
    for sent in summarizer(parser.document, OUTPUT_SENTENCES):
        print(sent)


def run_lsa():
    print("\n" + "*" * 30 + " LSA SUMMARY " + "*" * 30)
    summarizer = LsaSummarizer(stemmer)
    summarizer.stop_words = get_stop_words(LANG)
    for sent in summarizer(parser.document, OUTPUT_SENTENCES):
        print(sent)


def run_luhn():
    print("\n" + "*" * 30 + " LUHN SUMMARY " + "*" * 30)
    summarizer = LuhnSummarizer(stemmer)
    summarizer.stop_words = get_stop_words(LANG)
    for sent in summarizer(parser.document, OUTPUT_SENTENCES):
        print(sent)


def run_gensim():
    print("\n" + "*" * 30 + " GENSIM SUMMARY " + "*" * 30)
    print(gensim_summary(text))


def run_tldr_textrank():
    print("\n" + "*" * 30 + " PYTLDR TEXTRANK " + "*" * 30)
    tokenizer = TLDRTokenizer(LANG)
    summarizer = TextRankSummarizer(tokenizer)
    result = summarizer.summarize(text, length=4)
    print(result)


def run_tldr_lsa():
    print("\n" + "*" * 30 + " PYTLDR LSA " + "*" * 30)

    # You can switch between any LSA version:
    summarizer = TLDRLsa()     # Default
    # summarizer = LsaOzsoy()
    # summarizer = LsaSteinberger()

    summary = summarizer.summarize(
        text,
        topics=4,
        length=5,
        binary_matrix=True,
        topic_sigma_threshold=0.5
    )
    print(summary)


# ======================================================
#                      EXECUTE ALL
# ======================================================

run_lexrank()
run_lsa()
run_luhn()
run_gensim()
run_tldr_textrank()
run_tldr_lsa()
