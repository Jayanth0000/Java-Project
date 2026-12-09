import java.util.List;

/** Held-out evaluation with abstention-aware metrics. Spam is the positive class. */
public final class ModelEvaluation {
    private ModelEvaluation() {}

    public record Metrics(int total, int tp, int fp, int tn, int fn,
                          int abstainSpam, int abstainHam,
                          int insufficient, int uncertain) {
        public int classified() { return tp + fp + tn + fn; }
        public int abstentions() { return abstainSpam + abstainHam; }
        public int correct() { return tp + tn; }
        /** Returns null when the denominator is zero. */
        public Double coverage() { return ratio(classified(), total); }
        public Double accuracy() { return ratio(correct(), total); }
        public Double precision() { return ratio(tp, tp + fp); }
        public Double recall() { return ratio(tp, tp + fn); }
        public Double f1() { return ratio(2 * tp, 2 * tp + fp + fn); }
    }

    static Double ratio(int num, int den) { return den == 0 ? null : (double) num / den; }

    public static String fmt(Double v) { return v == null ? "N/A" : String.format("%.4f", v); }

    /** Builds metrics from counts directly (used by tests for hand-checkable examples). */
    public static Metrics fromCounts(int tp, int fp, int tn, int fn, int abstainSpam, int abstainHam) {
        return new Metrics(tp + fp + tn + fn + abstainSpam + abstainHam, tp, fp, tn, fn,
                abstainSpam, abstainHam, 0, 0);
    }

    public static Metrics evaluate(NaiveBayesClassifier model, List<DatasetLoader.Example> test) {
        if (test.isEmpty()) throw new IllegalArgumentException("Test dataset must not be empty");
        int tp = 0, fp = 0, tn = 0, fn = 0, aS = 0, aH = 0, ins = 0, unc = 0;
        for (DatasetLoader.Example ex : test) {
            NaiveBayesClassifier.Outcome o = model.predict(ex.text()).outcome();
            switch (o) {
                case SPAM: if (ex.spam()) tp++; else fp++; break;
                case NOT_SPAM: if (ex.spam()) fn++; else tn++; break;
                default:
                    if (o == NaiveBayesClassifier.Outcome.INSUFFICIENT_EVIDENCE) ins++; else unc++;
                    if (ex.spam()) aS++; else aH++;
            }
        }
        return new Metrics(test.size(), tp, fp, tn, fn, aS, aH, ins, unc);
    }

    public static String report(Metrics m) {
        StringBuilder sb = new StringBuilder();
        sb.append("--- Evaluation on held-out test set (spam = positive class) ---\n");
        sb.append("Total test examples        : ").append(m.total()).append('\n');
        sb.append("Classified (SPAM/NOT SPAM) : ").append(m.classified()).append('\n');
        sb.append("Abstentions                : ").append(m.abstentions())
          .append(" (insufficient evidence: ").append(m.insufficient())
          .append(", uncertain/tie: ").append(m.uncertain()).append(")\n");
        sb.append("  abstained, actual spam   : ").append(m.abstainSpam()).append('\n');
        sb.append("  abstained, actual ham    : ").append(m.abstainHam()).append('\n');
        sb.append("Correct                    : ").append(m.correct()).append('\n');
        sb.append("Coverage                   : ").append(fmt(m.coverage())).append('\n');
        sb.append("Overall accuracy           : ").append(fmt(m.accuracy()))
          .append("  (correct / total; abstentions count as unsuccessful)\n");
        sb.append("\nConfusion matrix (classified examples only):\n");
        sb.append("                 predicted SPAM   predicted NOT SPAM\n");
        sb.append(String.format("  actual spam    TP = %-12d FN = %d%n", m.tp(), m.fn()));
        sb.append(String.format("  actual ham     FP = %-12d TN = %d%n", m.fp(), m.tn()));
        if (m.classified() == 0) {
            sb.append("\nSpam precision/recall/F1: N/A (no examples were classified)\n");
        } else {
            sb.append("\nAmong classified examples:\n");
            sb.append("  Spam precision : ").append(fmt(m.precision()))
              .append(m.precision() == null ? " (no SPAM predictions)" : "").append('\n');
            sb.append("  Spam recall    : ").append(fmt(m.recall()))
              .append(m.recall() == null ? " (no classified actual-spam examples)" : "").append('\n');
            sb.append("  Spam F1        : ").append(fmt(m.f1()))
              .append(m.f1() == null ? " (no spam predicted or present)" : "").append('\n');
        }
        sb.append("Note: abstentions are excluded from the confusion matrix and precision/recall/F1.\n");
        return sb.toString();
    }
}
