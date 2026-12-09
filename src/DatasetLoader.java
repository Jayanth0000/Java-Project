import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** Loads and validates UTF-8 TSV files of the form: label<TAB>message (no header). */
public final class DatasetLoader {
    private DatasetLoader() {}

    /** One labelled message. spam == true means the label is "spam". */
    public record Example(boolean spam, String text) {}

    public static List<Example> load(Path file) throws IOException {
        List<String> lines;
        try {
            lines = Files.readAllLines(file, StandardCharsets.UTF_8);
        } catch (NoSuchFileException e) {
            throw new IOException("Dataset file not found: " + file);
        }
        return parse(lines, file.toString());
    }

    /** Parses lines; throws IllegalArgumentException naming the source and line number on any bad row. */
    public static List<Example> parse(List<String> lines, String source) {
        List<Example> out = new ArrayList<>();
        for (int i = 0; i < lines.size(); i++) {
            String line = lines.get(i);
            int lineNo = i + 1;
            if (i == 0 && line.startsWith("﻿")) line = line.substring(1);
            if (line.isBlank()) continue;
            String[] parts = line.split("\t", -1);
            if (parts.length != 2) {
                throw new IllegalArgumentException(source + " line " + lineNo
                        + ": expected exactly one tab separating label and message");
            }
            String label = parts[0];
            boolean spam;
            if (label.equals("spam")) spam = true;
            else if (label.equals("ham")) spam = false;
            else throw new IllegalArgumentException(source + " line " + lineNo
                    + ": invalid label '" + label + "' (must be spam or ham)");
            String text = parts[1].strip();
            if (text.isEmpty()) {
                throw new IllegalArgumentException(source + " line " + lineNo + ": empty message");
            }
            if (TextPreprocessor.tokenize(text).isEmpty()) {
                throw new IllegalArgumentException(source + " line " + lineNo + ": message has no usable tokens");
            }
            out.add(new Example(spam, text));
        }
        if (out.isEmpty()) throw new IllegalArgumentException(source + ": no examples found");
        return out;
    }
}
