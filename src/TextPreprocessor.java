import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Shared normalization and tokenization used for training, prediction and evaluation. */
public final class TextPreprocessor {
    private TextPreprocessor() {}

    /** Lowercases (Locale.ROOT), replaces non-letter/non-digit chars with spaces, splits on whitespace. */
    public static List<String> tokenize(String text) {
        List<String> tokens = new ArrayList<>();
        if (text == null) return tokens;
        String lower = text.toLowerCase(Locale.ROOT);
        StringBuilder sb = new StringBuilder(lower.length());
        lower.codePoints().forEach(cp -> {
            if (Character.isLetterOrDigit(cp)) sb.appendCodePoint(cp);
            else sb.append(' ');
        });
        for (String t : sb.toString().trim().split("\\s+")) {
            if (!t.isEmpty()) tokens.add(t);
        }
        return tokens;
    }
}
