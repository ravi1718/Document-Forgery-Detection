import os
import xml.etree.ElementTree as ET

# Your dataset root
dataset = "Aadhar-card-entity-detection-1"

sets = ["train", "valid"]

# Your class mapping (based on earlier discovery)
classes = ["AadhaarNumber", "DOB", "Gender", "Name"]

def convert(xml_file, txt_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    with open(txt_file, "w") as out:
        for obj in root.findall('object'):
            cls = obj.find('name').text

            # class id is stored as string integer e.g. "0"
            cls_id = int(cls)

            bbox = obj.find('bndbox')
            xmin = int(bbox.find('xmin').text)
            xmax = int(bbox.find('xmax').text)
            ymin = int(bbox.find('ymin').text)
            ymax = int(bbox.find('ymax').text)

            # convert to YOLO normalized format
            x_center = (xmin + xmax) / 2.0 / w
            y_center = (ymin + ymax) / 2.0 / h
            bw = (xmax - xmin) / w
            bh = (ymax - ymin) / h

            out.write(f"{cls_id} {x_center} {y_center} {bw} {bh}\n")


for subset in sets:
    subset_path = os.path.join(dataset, subset)
    out_imgs = os.path.join(subset_path, "images")
    out_lbls = os.path.join(subset_path, "labels")

    os.makedirs(out_imgs, exist_ok=True)
    os.makedirs(out_lbls, exist_ok=True)

    for f in os.listdir(subset_path):
        if f.endswith(".jpg") or f.endswith(".png"):
            # move image into images/
            os.rename(os.path.join(subset_path, f),
                      os.path.join(out_imgs, f))

        elif f.endswith(".xml"):
            xml_path = os.path.join(subset_path, f)
            txt_name = f.replace(".xml", ".txt")
            txt_path = os.path.join(out_lbls, txt_name)
            convert(xml_path, txt_path)
            os.remove(xml_path)

print("Conversion completed! Dataset ready for YOLO training.")
