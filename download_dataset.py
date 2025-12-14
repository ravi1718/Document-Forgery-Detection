from roboflow import Roboflow

rf = Roboflow(api_key="bdiRc9wc0vwiViNbnvXR")
project = rf.workspace("jizo").project("aadhar-card-entity-detection")
version = project.version(1)

# Download as Pascal VOC dataset
dataset = version.download("voc")

print("Dataset downloaded to:", dataset.location)
