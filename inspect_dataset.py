from datasets import load_dataset
from collections import Counter

dataset = load_dataset(
    "menes000/armocromia-12-season",
    split="test"
)

labels = dataset.features["label"].names

print(dataset)
print(labels)

seasons = [
    labels[label].split("_")[0]
    for label in dataset["label"]
]

print(Counter(seasons))

dataset[0]["image"].save("sample.png")
dataset.save_to_disk("./data/test")