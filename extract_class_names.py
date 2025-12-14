import os
import xml.etree.ElementTree as ET

xml_dir = "Aadhar-Card-Entity-Detection-1/train"
class_map = {}

# scan first 20 XML files to detect all names
count = 0
for file in os.listdir(xml_dir):
    if file.endswith(".xml"):
        tree = ET.parse(os.path.join(xml_dir, file))
        root = tree.getroot()

        for obj in root.findall("object"):
            class_id = obj.find("name").text.strip()
            if class_id not in class_map:
                print("Found class:", class_id, "in file:", file)
                class_map[class_id] = True

        count += 1
        if count > 20:  # scanning first 20 XML files is enough
            break

print("\nDetected Class IDs:", list(class_map.keys()))
