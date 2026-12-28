import numpy as np
import pytest

from prepare_data import SPLITS, clean_split


def images(n, seed):
    """Images aléatoires en grands carrés, bien distinctes les unes des autres."""
    small = np.random.default_rng(seed).integers(0, 256, (n, 18, 18, 3), dtype="uint8")
    return small.repeat(10, axis=1).repeat(10, axis=2)


@pytest.fixture(scope="module")
def cleaned():
    train, test = images(60, seed=1), images(6, seed=2)
    train[:6] = test       # fuites : images de test présentes dans train
    train[31] = train[30]  # répétition à l'intérieur de train
    x = {"train": train, "validation": test[:4], "test": test}
    y = {"train": np.arange(60) % 2, "validation": np.arange(4) % 2, "test": np.arange(6) % 2}
    return clean_split(x, y), x


def as_set(array):
    return {image.tobytes() for image in array}


def test_no_common_image(cleaned):
    data, _ = cleaned
    train, validation, test = (as_set(data[f"x_{s}"]) for s in SPLITS)
    assert not train & validation
    assert not train & test
    assert not validation & test


def test_only_duplicates_are_removed(cleaned):
    data, original = cleaned
    kept = np.concatenate([data["x_train"], data["x_validation"]])
    assert len(kept) == 60 - 6 - 1
    assert as_set(kept) == as_set(original["train"]) - as_set(original["test"])


def test_original_test_is_kept(cleaned):
    data, original = cleaned
    np.testing.assert_array_equal(data["x_test"], original["test"])


def test_labels_follow_images(cleaned):
    data, original = cleaned
    label = {image.tobytes(): i % 2 for i, image in enumerate(original["train"]) if i != 31}
    for split in ("train", "validation"):
        for image, y in zip(data[f"x_{split}"], data[f"y_{split}"]):
            assert label[image.tobytes()] == y


def test_validation_has_every_class(cleaned):
    data, _ = cleaned
    assert set(data["y_validation"]) == {0, 1}
