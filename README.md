# Spam Message Detector (Java, Multinomial Naive Bayes)

A small console application that classifies short text messages as **SPAM** or **NOT SPAM** using a Multinomial Naive Bayes classifier written from scratch in plain Java (standard library only). It was built as a CSE AI/ML engineering mini project.

## Objective and features

- Trains a Multinomial Naive Bayes model with Laplace smoothing on a labelled dataset.
- Classifies messages typed at the console.
- Evaluates the model on a separate held-out test set: accuracy, coverage, confusion matrix, precision, recall and F1.
- Abstains instead of guessing when the evidence is missing (**INSUFFICIENT EVIDENCE**) or the two scores are tied (**UNCERTAIN**).
- Validates the dataset strictly, so a bad row stops loading with its file name and line number.
- Includes dependency-free self-tests and Windows scripts for running and testing.

## Why Naive Bayes is supervised machine learning

The model learns from examples that already carry the correct answer (`spam` or `ham`). From those labelled examples it estimates how common each class is and how often each word appears in each class. It then applies what it learned to new, unlabelled messages. Learning from labelled input–output pairs is what makes it a supervised learning method.

## Prerequisites

- JDK 17 or newer (`java` and `javac`). Check with `java -version` and `javac -version`.
- If `JAVA_HOME` is set, the scripts use `%JAVA_HOME%\bin\javac.exe` and `java.exe`. Otherwise they use `javac` and `java` from `PATH`.
- No Maven, Gradle or external libraries are needed.

## Running on Windows

From PowerShell in the project folder:

```powershell
.\run.bat     # compile and start the application
.\test.bat    # compile and run the self-tests
```

Both scripts switch to their own folder first, so they work from any working directory and with paths that contain spaces (for example `"C:\Projects\Java Project\run.bat"`). Each run recompiles the required sources into `out\`, and the scripts stop with a nonzero exit code if compilation or a test fails.

Manual compilation from the project root:

```powershell
New-Item -ItemType Directory -Force out | Out-Null
javac -encoding UTF-8 --release 17 -d out src\*.java
if ($LASTEXITCODE -eq 0) { java -cp out SpamDetector }
```

Manual tests:

```powershell
javac -encoding UTF-8 --release 17 -d out src\*.java tests\*.java
if ($LASTEXITCODE -eq 0) { java -cp out ClassifierSelfTest }
```

Run the application from the project root, because it reads `data\train.tsv` and `data\test.tsv` relative to that folder.

## Project structure

```
src/
  SpamDetector.java          console menu and user interaction
  NaiveBayesClassifier.java  training, scoring, prediction, model statistics
  TextPreprocessor.java      shared normalization and tokenization
  DatasetLoader.java         UTF-8 TSV parsing and validation
  ModelEvaluation.java       held-out evaluation and metrics
tests/
  ClassifierSelfTest.java    dependency-free self-tests
data/
  train.tsv                  44 training messages (22 spam, 22 ham)
  test.tsv                   16 test messages (8 spam, 8 ham)
run.bat, test.bat            Windows scripts
```

## Dataset format

UTF-8, tab-separated, with no header row and one message per line:

```
spam<TAB>Congratulations! You have won a lottery prize...
ham<TAB>The assignment submission is due tomorrow at noon
```

- `spam`: an unwanted message, such as a scam, phishing or aggressive promotion.
- `ham`: a normal, legitimate message.

Labels must be exactly `spam` or `ham`. Blank lines are ignored. The loader rejects a row, naming the file and line number, when the tab is missing, the row has extra tabs, the label is invalid, or the message is empty or has no letters or digits. Training also fails clearly if a class is missing or a file does not exist.

The data covers prize scams, phishing, urgent payment demands, promotions, meeting reminders, class updates and personal chat. Some legitimate messages use words like "free" and "offer", so no single word decides the label. No message is repeated within or across the files after normalization, and the test set is never used for training.

## Preprocessing

Training, prediction and evaluation all apply the same steps:

1. Lowercase the text using `Locale.ROOT`.
2. Replace every character that is not a Unicode letter or digit with a space.
3. Split on whitespace and drop empty tokens.
4. Keep repeated words, because their counts matter.

There is no stemming or stop-word removal. The rule is Unicode-aware, but the data and demonstration are in English.

## How training and prediction work

**Training** counts, from `train.tsv` only:

- the number of documents per class and in total,
- how often each word occurs in each class,
- the total number of tokens per class,
- the vocabulary, meaning every distinct training word.

**Bayes' theorem:** `P(class | message) ∝ P(class) × P(message | class)`. Naive Bayes assumes the words are independent given the class, so `P(message | class)` becomes a product of per-word probabilities.

**Implemented log score** for each class *c* (natural log, alpha = 1):

```
score(c) = log(docs(c) / totalDocs)
         + Σ over known words w in the input:
             count_in_input(w) × log( (count(w, c) + 1) / (totalTokens(c) + |V|) )
```

The class with the higher score wins.

**Laplace smoothing** adds 1 to every word count. Without it, a word never seen in one class would get probability 0 and wipe out that class's entire score.

**Why logarithms:** multiplying many small probabilities underflows to 0 in floating point. Adding logs is numerically stable and gives the same ranking.

### Unknown-word and tie policies

- Words not in the training vocabulary are ignored.
- If **no** input word is in the vocabulary, the result is **INSUFFICIENT EVIDENCE**. The program never gives a label based on the class priors alone.
- If `|score(spam) − score(ham)| ≤ 1e-12`, the result is **UNCERTAIN**.
- Empty or punctuation-only input gets a validation message instead of a prediction.
- Scores are log-scores, not calibrated probabilities, so the program does not show "confidence %".

## Evaluation results (measured)

These are the actual output of menu option 2 on `data/test.tsv`:

| Metric | Value |
|---|---|
| Total test examples | 16 |
| Classified / abstentions | 16 / 0 |
| Correct | 16 |
| Coverage | 1.0000 |
| Overall accuracy | 1.0000 |
| Confusion matrix | TP 8, FN 0, FP 0, TN 8 |
| Spam precision / recall / F1 | 1.0000 / 1.0000 / 1.0000 |

A perfect score on 16 hand-written synthetic messages does **not** mean the model would work well on real messages. The test set is tiny, and both files were written by the same author in a similar style.

### Metric definitions and abstentions

Spam is the positive class:

- TP = actual spam predicted spam
- FP = actual ham predicted spam
- TN = actual ham predicted ham
- FN = actual spam predicted ham

The formulas are:

- Coverage = classified / total
- Overall accuracy = correct / total
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = 2TP / (2TP + FP + FN)

Abstentions (insufficient evidence or ties) count as unsuccessful in **overall accuracy**. They are excluded from the 2×2 confusion matrix and from precision, recall and F1, but they are still reported by actual class. When a denominator is zero, the program prints `N/A` and never `NaN` or `Infinity`.

## Example console session (actual output)

```
Model trained on 44 messages.

=== Spam Message Detector ===
1. Classify a message
2. Evaluate the model
3. Show model information
4. Exit
Choose an option (1-4): 1
Enter message: Win a free cash prize now, click to claim
Prediction: SPAM
Recognized tokens (in training vocabulary): 9 of 9

Choose an option (1-4): 1
Enter message: Can we meet after class to discuss the assignment
Prediction: NOT SPAM
Recognized tokens (in training vocabulary): 7 of 9

Choose an option (1-4): 1
Enter message: xyzzy qwerty
Prediction: INSUFFICIENT EVIDENCE
Recognized tokens (in training vocabulary): 0 of 2
None of the words appeared in the training data, so no label is given.

Choose an option (1-4): abc
Invalid choice. Please enter a number from 1 to 4.

Choose an option (1-4): 4
Goodbye.
```

The menu is printed again before each prompt; the repeats are trimmed here.

## Limitations

- The datasets are small, synthetic and written for teaching, so they cannot establish real-world performance. The model has not been validated on real SMS or email data.
- The model assumes word independence and ignores word order.
- It handles English only, with no stemming, URL handling or spelling normalization.
- Scores are not calibrated probabilities.

## Possible future improvements

- Train and evaluate on a public corpus such as the UCI SMS Spam Collection, using cross-validation.
- Add bigrams, URL and number tokens, and stop-word handling.
- Tune alpha on a validation set.
- Save the trained model to disk and load it later.
- Add probability calibration and a decision threshold.

## Viva questions

1. **Why is it called "naive"?** It assumes every word is independent of the others given the class. That is rarely true, but it makes the model simple and it often works well.
2. **What does Laplace smoothing solve?** It solves the zero-probability problem. A word unseen in one class would otherwise make that class's likelihood 0.
3. **Why use log probabilities?** Multiplying many small numbers underflows to 0. Adding logs avoids this and keeps the same ranking.
4. **Why can accuracy be lower than precision and recall here?** Accuracy divides by all examples and counts abstentions as failures. Precision and recall use only the classified examples.
5. **Why keep a separate test set?** Measuring on training data overstates performance. A held-out set estimates how the model handles unseen messages, although only roughly with data this small.

## Verification

Verified using Amazon Corretto JDK 21 with `javac --release 17`.
The dependency-free suite passes 35 checks covering formula correctness,
repeated words, smoothing, ties, unknown words, UTF-8 parsing, malformed data,
empty datasets, abstentions, and metric denominators.
Console smoke checks cover normal classification, empty and punctuation-only
messages, invalid menu choices, evaluation, model information, Exit, and EOF.

## Publication

This project is intended for a public GitHub repository. Public visibility
alone does not grant an open-source license. No license has been selected.