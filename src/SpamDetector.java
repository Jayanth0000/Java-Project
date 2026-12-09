import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.Charset;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

/** Console entry point for the Spam Message Detector. Run from the project root. */
public final class SpamDetector {
    private static final Path TRAIN = Paths.get("data", "train.tsv");
    private static final Path TEST = Paths.get("data", "test.tsv");

    public static void main(String[] args) throws IOException {
        NaiveBayesClassifier model;
        try {
            model = NaiveBayesClassifier.train(DatasetLoader.load(TRAIN));
        } catch (IOException | IllegalArgumentException e) {
            System.err.println("Startup error: could not train model: " + e.getMessage());
            System.err.println("Run the program from the project root (run.bat does this automatically).");
            System.exit(1);
            return;
        }
        BufferedReader in = new BufferedReader(new InputStreamReader(System.in, Charset.defaultCharset()));
        System.out.println("Model trained on " + model.documentCount() + " messages.");
        while (true) {
            System.out.println();
            System.out.println("=== Spam Message Detector ===");
            System.out.println("1. Classify a message");
            System.out.println("2. Evaluate the model");
            System.out.println("3. Show model information");
            System.out.println("4. Exit");
            System.out.print("Choose an option (1-4): ");
            System.out.flush();
            String line = in.readLine();
            if (line == null) { System.out.println(); System.out.println("End of input. Goodbye."); return; }
            switch (line.trim()) {
                case "1":
                    if (!classify(in, model)) { System.out.println(); System.out.println("End of input. Goodbye."); return; }
                    break;
                case "2": evaluate(model); break;
                case "3": info(model); break;
                case "4": System.out.println("Goodbye."); return;
                default: System.out.println("Invalid choice. Please enter a number from 1 to 4.");
            }
        }
    }

    /** Returns false on EOF. */
    private static boolean classify(BufferedReader in, NaiveBayesClassifier model) throws IOException {
        System.out.print("Enter message: ");
        System.out.flush();
        String msg = in.readLine();
        if (msg == null) return false;
        if (msg.isBlank()) { System.out.println("Please enter a non-empty message."); return true; }
        if (TextPreprocessor.tokenize(msg).isEmpty()) {
            System.out.println("The message has no letters or digits to analyse.");
            return true;
        }
        NaiveBayesClassifier.Prediction p = model.predict(msg);
        System.out.println("Prediction: " + p.outcome().label());
        System.out.println("Recognized tokens (in training vocabulary): " + p.recognizedTokens()
                + " of " + p.totalTokens());
        if (p.outcome() == NaiveBayesClassifier.Outcome.INSUFFICIENT_EVIDENCE) {
            System.out.println("None of the words appeared in the training data, so no label is given.");
        } else if (p.outcome() == NaiveBayesClassifier.Outcome.UNCERTAIN) {
            System.out.println("The spam and ham scores are tied, so no label is given.");
        }
        return true;
    }

    private static void evaluate(NaiveBayesClassifier model) {
        try {
            List<DatasetLoader.Example> test = DatasetLoader.load(TEST);
            System.out.print(ModelEvaluation.report(ModelEvaluation.evaluate(model, test)));
        } catch (IOException | IllegalArgumentException e) {
            System.out.println("Evaluation error: " + e.getMessage());
            System.out.println("The trained model is unchanged.");
        }
    }

    private static void info(NaiveBayesClassifier model) {
        System.out.println("--- Model information ---");
        System.out.println("Training documents : " + model.documentCount());
        System.out.println("Spam documents     : " + model.spamDocumentCount());
        System.out.println("Ham documents      : " + model.hamDocumentCount());
        System.out.println("Vocabulary size    : " + model.vocabularySize());
        System.out.println("Algorithm: Multinomial Naive Bayes with Laplace smoothing (alpha = 1).");
        System.out.println("It adds the log prior of each class to the log likelihood of every known word");
        System.out.println("and picks the class with the higher score. Unknown words are ignored.");
        System.out.println("Limitations: tiny synthetic English dataset, assumes words are independent,");
        System.out.println("scores are not calibrated probabilities, not validated on real-world data.");
    }
}
