# Install first:
# pip install pyteaser
# Then run this script directly.
#
# You may also call: Summarize(custom_title, custom_text)

from pyteaser import Summarize, SummarizeUrl

# ---- Article information ----
title = u"Framework for Partitioning and Execution of Data Stream Applications in Mobile Cloud Computing"
content = (
    u"The contribution of cloud computing and mobile computing technologies lead to the newly emerging mobile "
    u"cloud computing paradigm. Three major approaches have been proposed for mobile cloud applications: "
    u"1) extending the access to cloud services to mobile devices; 2) enabling mobile devices to work collaboratively "
    u"as cloud resource providers; 3) augmenting the execution of mobile applications on portable devices using cloud "
    u"resources. In this paper, we focus on the third approach in supporting mobile data stream applications. More "
    u"specifically, we study how to optimize the computation partitioning of a data stream application between mobile "
    u"and cloud to achieve maximum speed/throughput in processing the streaming data. To the best of our knowledge, "
    u"it is the first work to study the partitioning problem for mobile data stream applications, where the optimization "
    u"is placed on achieving high throughput of processing the streaming data rather than minimizing the makespan of "
    u"executions as in other applications. We first propose a framework to provide runtime support for the dynamic "
    u"computation partitioning and execution of the application. Different from existing works, the framework not only "
    u"allows the dynamic partitioning for a single user but also supports the sharing of computation instances among "
    u"multiple users in the cloud to achieve efficient utilization of the underlying cloud resources. Meanwhile, the "
    u"framework has better scalability because it is designed on the elastic cloud fabrics. Based on the framework, "
    u"we design a genetic algorithm for optimal computation partition. Both numerical evaluation and real world "
    u"experiment have been performed, and the results show that the partitioned application can achieve at least two "
    u"times better performance in terms of throughput than the application without partitioning."
)

# ---- Generate summary ----
summary_sentences = Summarize(title, content)

print("\n" + "*" * 25 + " ONE SENTENCE SUMMARY " + "*" * 25)
print(summary_sentences[0])

print("\n" + "*" * 25 + " TWO SENTENCE SUMMARY " + "*" * 25)
print(summary_sentences[:2])
