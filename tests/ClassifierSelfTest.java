import java.util.Arrays;
import java.util.List;

/** Dependency-free self tests. Exits with status 1 if any test fails. */
public final class ClassifierSelfTest {
    private static int passed = 0, failed = 0;

    private static void check(String name, boolean ok) {
        if (ok) { passed++; System.out.println("PASS " + name); }
        else { failed++; System.out.println("FAIL " + name); }
    }

    private static void expectThrows(String name, String mustContain, Runnable r) {
        try { r.run(); check(name + " (no exception thrown)", false); }
        catch (IllegalArgumentException e) {
            check(name, e.getMessage() != null && e.getMessage().contains(mustContain));
        }
    }

    private static NaiveBayesClassifier fixture() {
        return NaiveBayesClassifier.train(DatasetLoader.parse(Arrays.asList(
                "spam\tfree prize money",
                "spam\twin free cash prize",
                "ham\tmeeting at noon",
                "ham\tlunch meeting tomorrow"), "fixture"));
    }

    public static void main(String[] args) {
        NaiveBayesClassifier m = fixture();

        check("tokenizer lowercases and splits punctuation",
                TextPreprocessor.tokenize("FREE!!prize, now").equals(List.of("free", "prize", "now")));
        check("tokenizer keeps repeated words",
                TextPreprocessor.tokenize("win win").equals(List.of("win", "win")));

        check("fixture statistics", m.documentCount() == 4 && m.spamDocumentCount() == 2
                && m.vocabularySize() == 10 && m.spamTokenTotal() == 7 && m.hamTokenTotal() == 6);

        check("spam prediction", m.predict("free prize").outcome() == NaiveBayesClassifier.Outcome.SPAM);
        check("ham prediction", m.predict("meeting tomorrow").outcome() == NaiveBayesClassifier.Outcome.NOT_SPAM);

        // Hand-checked score: log(2/4) + log((2+1)/(7+10)) for "free" in spam
        NaiveBayesClassifier.Prediction pf = m.predict("free");
        check("spam score matches formula", Math.abs(pf.spamScore() - (Math.log(0.5) + Math.log(3.0 / 17))) < 1e-12);
        check("ham score uses Laplace smoothing", Math.abs(pf.hamScore() - (Math.log(0.5) + Math.log(1.0 / 16))) < 1e-12);
        check("scores are finite", Double.isFinite(pf.spamScore()) && Double.isFinite(pf.hamScore()));

        NaiveBayesClassifier.Prediction p2 = m.predict("free free");
        check("repeated word doubles contribution",
                Math.abs((p2.spamScore() - Math.log(0.5)) - 2 * (pf.spamScore() - Math.log(0.5))) < 1e-12);

        NaiveBayesClassifier.Prediction pu = m.predict("free zebra unicorn");
        check("unknown words ignored", pu.outcome() == pf.outcome()
                && pu.spamScore() == pf.spamScore() && pu.hamScore() == pf.hamScore()
                && pu.recognizedTokens() == 1 && pu.totalTokens() == 3);

        check("entirely unknown -> insufficient evidence",
                m.predict("zebra unicorn").outcome() == NaiveBayesClassifier.Outcome.INSUFFICIENT_EVIDENCE);

        NaiveBayesClassifier sym = NaiveBayesClassifier.train(DatasetLoader.parse(Arrays.asList(
                "spam\talpha", "ham\tbeta"), "sym"));
        check("symmetric fixture -> uncertain tie",
                sym.predict("alpha beta").outcome() == NaiveBayesClassifier.Outcome.UNCERTAIN);

        String before = m.documentCount() + "/" + m.vocabularySize() + "/" + m.spamTokenTotal();
        m.predict("brand new words here free");
        check("prediction does not modify model",
                before.equals(m.documentCount() + "/" + m.vocabularySize() + "/" + m.spamTokenTotal()));

        expectThrows("missing class rejected", "both spam and ham",
                () -> NaiveBayesClassifier.train(DatasetLoader.parse(List.of("spam\tfree cash"), "one")));
        expectThrows("missing tab rejected with line number", "bad.tsv line 2",
                () -> DatasetLoader.parse(List.of("ham\tok", "spam no tab"), "bad.tsv"));
        expectThrows("invalid label rejected", "invalid label 'Spam'",
                () -> DatasetLoader.parse(List.of("Spam\thello"), "bad.tsv"));
        expectThrows("extra tab rejected", "line 1",
                () -> DatasetLoader.parse(List.of("ham\thello\tthere"), "bad.tsv"));
        expectThrows("empty message rejected", "empty message",
                () -> DatasetLoader.parse(List.of("ham\t   "), "bad.tsv"));
        expectThrows("punctuation-only message rejected", "no usable tokens",
                () -> DatasetLoader.parse(List.of("spam\t!!!"), "bad.tsv"));
        check("blank lines ignored", DatasetLoader.parse(List.of("", "ham\thi", "  "), "x").size() == 1);
        try {
            DatasetLoader.load(java.nio.file.Paths.get("no_such_dir", "missing.tsv"));
            check("missing file rejected", false);
        } catch (java.io.IOException e) {
            check("missing file rejected", e.getMessage().contains("not found"));
        }

        // Hand-checkable metrics: TP=3 FP=1 TN=4 FN=2, abstain 1 spam + 1 ham, total 12
        ModelEvaluation.Metrics mt = ModelEvaluation.fromCounts(3, 1, 4, 2, 1, 1);
        check("metric counts", mt.total() == 12 && mt.classified() == 10 && mt.abstentions() == 2 && mt.correct() == 7);
        check("coverage", Math.abs(mt.coverage() - 10.0 / 12) < 1e-12);
        check("accuracy counts abstentions as wrong", Math.abs(mt.accuracy() - 7.0 / 12) < 1e-12);
        check("precision", Math.abs(mt.precision() - 0.75) < 1e-12);
        check("recall", Math.abs(mt.recall() - 0.6) < 1e-12);
        check("f1", Math.abs(mt.f1() - 6.0 / 9) < 1e-12);

        ModelEvaluation.Metrics z = ModelEvaluation.fromCounts(0, 0, 3, 0, 0, 0);
        check("zero denominators -> N/A", z.precision() == null && z.recall() == null && z.f1() == null
                && ModelEvaluation.fmt(z.precision()).equals("N/A"));
        ModelEvaluation.Metrics none = ModelEvaluation.fromCounts(0, 0, 0, 0, 2, 1);
        String rep = ModelEvaluation.report(none);
        check("nothing classified -> N/A, no NaN", rep.contains("N/A (no examples were classified)")
                && !rep.contains("NaN") && !rep.contains("Infinity") && none.coverage() == 0.0);

        System.out.println();
        ModelEvaluation.Metrics observed = ModelEvaluation.evaluate(sym, List.of(
                new DatasetLoader.Example(true, "alpha"),
                new DatasetLoader.Example(false, "beta"),
                new DatasetLoader.Example(true, "alpha beta"),
                new DatasetLoader.Example(false, "unknownword")));
        check("evaluation counts ties and unknown words by actual class",
                observed.total() == 4 && observed.tp() == 1 && observed.tn() == 1
                && observed.abstainSpam() == 1 && observed.abstainHam() == 1
                && observed.uncertain() == 1 && observed.insufficient() == 1
                && observed.coverage() == 0.5 && observed.accuracy() == 0.5);
        expectThrows("empty evaluation rejected", "must not be empty",
                () -> ModelEvaluation.evaluate(m, List.of()));
        expectThrows("empty dataset rejected", "no examples",
                () -> DatasetLoader.parse(List.of("", "  "), "empty.tsv"));
        check("Unicode tokenization", TextPreprocessor.tokenize("CAFÉ, 東京 １２!")
                .equals(List.of("café", "東京", "１２")));
        java.nio.file.Path temp = null;
        try {
            temp = java.nio.file.Files.createTempFile("spam-detector-test-", ".tsv");
            java.nio.file.Files.writeString(temp, "ham\tcafé meeting\n", java.nio.charset.StandardCharsets.UTF_8);
            check("UTF-8 file loading", DatasetLoader.load(temp).get(0).text().equals("café meeting"));
            java.nio.file.Files.writeString(temp, "invalid\tmessage\n", java.nio.charset.StandardCharsets.UTF_8);
            final java.nio.file.Path badFile = temp;
            try {
                DatasetLoader.load(badFile);
                check("malformed file rejected with path and line", false);
            } catch (IllegalArgumentException e) {
                check("malformed file rejected with path and line",
                        e.getMessage().contains(badFile.toString()) && e.getMessage().contains("line 1"));
            }
        } catch (java.io.IOException e) {
            check("temporary dataset IO", false);
        } finally {
            if (temp != null) {
                try { java.nio.file.Files.deleteIfExists(temp); }
                catch (java.io.IOException e) { check("temporary file cleanup", false); }
            }
        }
        System.out.println("Self-test summary: " + passed + " passed, " + failed + " failed");
        if (failed > 0) System.exit(1);
    }
}
