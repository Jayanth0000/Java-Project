import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Multinomial Naive Bayes with Laplace (add-one) smoothing, written from scratch. */
public final class NaiveBayesClassifier {
    public static final double ALPHA = 1.0;
    public static final double TIE_EPSILON = 1e-12;

    public enum Outcome { SPAM, NOT_SPAM, INSUFFICIENT_EVIDENCE, UNCERTAIN;
        public String label() {
            switch (this) {
                case SPAM: return "SPAM";
                case NOT_SPAM: return "NOT SPAM";
                case INSUFFICIENT_EVIDENCE: return "INSUFFICIENT EVIDENCE";
                default: return "UNCERTAIN";
            }
        }
    }

    /** Result of a prediction. Scores are log-scores, not probabilities. */
    public record Prediction(Outcome outcome, double spamScore, double hamScore,
                             int totalTokens, int recognizedTokens) {}

    private final int spamDocs;
    private final int hamDocs;
    private final Map<String, Integer> spamCounts;
    private final Map<String, Integer> hamCounts;
    private final long spamTokenTotal;
    private final long hamTokenTotal;
    private final int vocabularySize;

    private NaiveBayesClassifier(int spamDocs, int hamDocs, Map<String, Integer> spamCounts,
                                 Map<String, Integer> hamCounts, long spamTokenTotal,
                                 long hamTokenTotal, int vocabularySize) {
        this.spamDocs = spamDocs;
        this.hamDocs = hamDocs;
        this.spamCounts = spamCounts;
        this.hamCounts = hamCounts;
        this.spamTokenTotal = spamTokenTotal;
        this.hamTokenTotal = hamTokenTotal;
        this.vocabularySize = vocabularySize;
    }

    /** Trains a model. Requires both classes and a nonempty vocabulary. */
    public static NaiveBayesClassifier train(List<DatasetLoader.Example> data) {
        int spamDocs = 0, hamDocs = 0;
        long spamTok = 0, hamTok = 0;
        Map<String, Integer> spam = new HashMap<>();
        Map<String, Integer> ham = new HashMap<>();
        for (DatasetLoader.Example ex : data) {
            List<String> tokens = TextPreprocessor.tokenize(ex.text());
            Map<String, Integer> target = ex.spam() ? spam : ham;
            if (ex.spam()) { spamDocs++; spamTok += tokens.size(); }
            else { hamDocs++; hamTok += tokens.size(); }
            for (String t : tokens) target.merge(t, 1, Integer::sum);
        }
        if (spamDocs == 0 || hamDocs == 0) {
            throw new IllegalArgumentException("Training data must contain both spam and ham examples (spam="
                    + spamDocs + ", ham=" + hamDocs + ")");
        }
        java.util.Set<String> vocab = new java.util.HashSet<>(spam.keySet());
        vocab.addAll(ham.keySet());
        if (vocab.isEmpty()) throw new IllegalArgumentException("Training vocabulary is empty");
        return new NaiveBayesClassifier(spamDocs, hamDocs, Map.copyOf(spam), Map.copyOf(ham),
                spamTok, hamTok, vocab.size());
    }

    public boolean inVocabulary(String word) {
        return spamCounts.containsKey(word) || hamCounts.containsKey(word);
    }

    /** Predicts a label. Does not modify the model. Empty token lists should be validated by the caller. */
    public Prediction predict(String text) {
        List<String> tokens = TextPreprocessor.tokenize(text);
        Map<String, Integer> inputCounts = new HashMap<>();
        int recognized = 0;
        for (String t : tokens) {
            if (inVocabulary(t)) { inputCounts.merge(t, 1, Integer::sum); recognized++; }
        }
        int totalDocs = spamDocs + hamDocs;
        double spamScore = Math.log((double) spamDocs / totalDocs);
        double hamScore = Math.log((double) hamDocs / totalDocs);
        double spamDenom = spamTokenTotal + ALPHA * vocabularySize;
        double hamDenom = hamTokenTotal + ALPHA * vocabularySize;
        for (Map.Entry<String, Integer> e : inputCounts.entrySet()) {
            int n = e.getValue();
            spamScore += n * Math.log((spamCounts.getOrDefault(e.getKey(), 0) + ALPHA) / spamDenom);
            hamScore += n * Math.log((hamCounts.getOrDefault(e.getKey(), 0) + ALPHA) / hamDenom);
        }
        Outcome outcome;
        if (recognized == 0) outcome = Outcome.INSUFFICIENT_EVIDENCE;
        else if (Math.abs(spamScore - hamScore) <= TIE_EPSILON) outcome = Outcome.UNCERTAIN;
        else outcome = spamScore > hamScore ? Outcome.SPAM : Outcome.NOT_SPAM;
        return new Prediction(outcome, spamScore, hamScore, tokens.size(), recognized);
    }

    public int documentCount() { return spamDocs + hamDocs; }
    public int spamDocumentCount() { return spamDocs; }
    public int hamDocumentCount() { return hamDocs; }
    public int vocabularySize() { return vocabularySize; }
    public long spamTokenTotal() { return spamTokenTotal; }
    public long hamTokenTotal() { return hamTokenTotal; }
}
