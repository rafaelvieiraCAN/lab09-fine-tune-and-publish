# Lab 09 Findings

The best performing fine-tuned DistilBERT model achieved approximately 90.4% accuracy on the held-out test set and 95.0% accuracy on a separate set of 40 custom messages.

Compared with the baseline methods, the fine-tuned model produced the strongest overall performance on support-ticket classification. The model successfully distinguished among the four categories: billing, bike_fault, station, and account.

The results suggest that transfer learning was effective for this task. DistilBERT was able to leverage pretrained language understanding and adapt it to the ticket-routing problem. One possible reason is that support messages often contain keywords and patterns that are well represented in the pretrained model. Another reason is that the training data provided sufficient examples for each class.

The custom set of 40 manually written messages achieved 95% accuracy, which was slightly higher than the held-out test accuracy. This suggests that the model generalized reasonably well beyond the generated training examples and was not simply memorizing patterns.

Based on the evidence, I would recommend using the fine-tuned DistilBERT model as a ticket-routing assistant. It achieved strong performance while maintaining consistent results on unseen examples.

One limitation is that the training data was synthetically generated. Real customer messages may contain more ambiguity, spelling mistakes, and mixed topics than the generated dataset.