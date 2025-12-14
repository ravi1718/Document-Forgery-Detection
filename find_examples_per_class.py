import os
import xml.etree.ElementTree as ET

xml_dir = "Aadhar-Card-Entity-Detection-1/train"

examples = {}

for file in os.listdir(xml_dir):
    if file.endswith(".xml"):
        tree = ET.parse(os.path.join(xml_dir, file))
        root = tree.getroot()

        for obj in root.findall("object"):
            class_id = obj.find("name").text.strip()

            if class_id not in examples:
                examples[class_id] = file

        if len(examples) == 4:  # stop if all classes found
            break

print("Example XML files per class:")
for k, v in examples.items():
    print(f"Class {k} → {v}")
