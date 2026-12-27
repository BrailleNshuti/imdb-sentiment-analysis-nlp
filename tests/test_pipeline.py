import json
import unittest
from pathlib import Path
import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sentiment_pipeline import (
    preprocess, stratified_split, stratified_subset, fit_features, metrics,
    binary_transformer_labels,
)


class PipelineTests(unittest.TestCase):
    def test_stratified_deterministic_disjoint_split(self):
        labels = np.asarray([0] * 50 + [1] * 50)
        train, val = stratified_split(labels, validation_size=0.2)
        train2, val2 = stratified_split(labels, validation_size=0.2)
        np.testing.assert_array_equal(train, train2)
        np.testing.assert_array_equal(val, val2)
        self.assertEqual(len(train), 80)
        self.assertEqual(len(val), 20)
        self.assertEqual(set(train) & set(val), set())
        self.assertEqual(set(train) | set(val), set(range(100)))
        np.testing.assert_array_equal(np.bincount(labels[train]), [40, 40])
        np.testing.assert_array_equal(np.bincount(labels[val]), [10, 10])

    def test_subsets_are_training_only_and_stratified(self):
        labels = np.asarray([0] * 50 + [1] * 50)
        train, val = stratified_split(labels, validation_size=0.2)
        chosen = stratified_subset(train, labels, 20)
        self.assertEqual(len(chosen), 20)
        self.assertTrue(set(chosen).issubset(train))
        self.assertFalse(set(chosen).intersection(val))
        np.testing.assert_array_equal(np.bincount(labels[chosen]), [10, 10])
        np.testing.assert_array_equal(stratified_subset(train, labels, len(train)), train)

    def test_validation_only_word_never_enters_vocabulary(self):
        vec, X_train, X_val = fit_features(
            ["great story", "dull plot"], ["validationexclusive great"]
        )
        self.assertNotIn("validationexclusive", vec.vocabulary_)
        self.assertEqual(X_train.shape[0], 2)
        self.assertEqual(X_val.shape[0], 1)
        self.assertEqual(X_val.nnz, 1)
        before = vec.vocabulary_.copy()
        before_idf = vec.idf_.copy()
        vec.transform(["testexclusive story"])
        self.assertEqual(vec.vocabulary_, before)
        np.testing.assert_array_equal(vec.idf_, before_idf)

    def test_negation_ascii_curly_and_special_contractions(self):
        for text in ["didn't enjoy", "didn\u2019t enjoy", "can't enjoy", "won't enjoy", "cannot enjoy", "not enjoy"]:
            with self.subTest(text=text):
                self.assertIn("not enjoy", preprocess(text))
        self.assertIn("never enjoy", preprocess("Never enjoy"))
        self.assertIn("no enjoyment", preprocess("No enjoyment"))

    def test_without_preserved_as_a_negation_cue(self):
        self.assertEqual(preprocess("without joy"), "without joy")
        self.assertNotEqual(preprocess("without joy"), preprocess("with joy"))

    def test_preserve_negation_and_meaningful_sentiment_words(self):
        for cue in ["nothing", "nobody", "none", "neither", "noone", "nowhere"]:
            with self.subTest(cue=cue):
                self.assertIn(cue, preprocess(f"{cue} enjoyed the film").split())
        self.assertEqual(preprocess("empty sincere serious cry"), "empty sincere serious cry")
        self.assertEqual(preprocess("a x and the great film"), "great film")

    def test_angle_brackets_not_html_preserve_the_words_between(self):
        self.assertEqual(preprocess("Great<br /><br />film"), "great film")
        result = preprocess("I <3 this wonderful film, a joy to watch -> see it")
        self.assertTrue({"wonderful", "film", "joy", "watch"}.issubset(result.split()))
        self.assertIn("dreadful mess", preprocess("Rated it < 5 stars, a dreadful mess, my friend gave > 8"))

    def test_undefined_positive_metrics_are_zero(self):
        self.assertEqual(metrics([0, 0], [0, 0]), {
            "accuracy": 1.0, "precision_positive": 0.0,
            "recall_positive": 0.0, "f1_positive": 0.0,
        })

    def test_transformer_labels_are_explicit_and_unknown_rejected(self):
        np.testing.assert_array_equal(binary_transformer_labels([
            {"label": "NEGATIVE"}, {"label": "POSITIVE"},
        ]), [0, 1])
        for value in [{"label": "UNKNOWN"}, {}, {"label": None}, {"label": []}, "POSITIVE"]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "POSITIVE or NEGATIVE"):
                    binary_transformer_labels([value])

    def test_synthetic_train_validation_pipeline(self):
        labels = np.asarray([0] * 10 + [1] * 10)
        reviews = ["dull boring plot"] * 10 + ["great wonderful story"] * 10
        train, val = stratified_split(labels, validation_size=0.2)
        clean = [preprocess(text) for text in reviews]
        _, X_train, X_val = fit_features([clean[i] for i in train], [clean[i] for i in val])
        for model in [MultinomialNB(), LinearSVC(random_state=42)]:
            model.fit(X_train, labels[train])
            self.assertEqual(metrics(labels[val], model.predict(X_val))["f1_positive"], 1.0)

    def test_metrics_positive_class(self):
        result = metrics([1, 1, 0, 0], [1, 0, 0, 0])
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["precision_positive"], 1.0)
        self.assertEqual(result["recall_positive"], 0.5)
        self.assertAlmostEqual(result["f1_positive"], 2 / 3)

    def test_notebook_is_clean_and_compiles(self):
        path = Path(__file__).resolve().parents[1] / "PROJECT_NLP.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        ids = [cell["id"] for cell in notebook["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        source = []
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
                text = "".join(cell["source"])
                compile(text, str(path) + ":" + cell["id"], "exec")
                source.append(text)
        program = "\n".join(source)
        self.assertNotIn("validation_split=", program)
        self.assertIn("validation_data=", program)
        self.assertLess(program.index("stratified_split(train_labels"), program.index("fit_features(clean_train"))
        self.assertLess(program.index("model_nn.fit("), program.index('test_labels ='))
        self.assertNotIn("!pip install", program)
        self.assertIn("binary_transformer_labels(transformer_outputs)", program)
        self.assertNotIn('1 if value["label"] == "POSITIVE" else 0', program)


if __name__ == "__main__":
    unittest.main()
