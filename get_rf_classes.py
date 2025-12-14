from roboflow import Roboflow

rf = Roboflow(api_key="bdiRc9wc0vwiViNbnvXR")
project = rf.workspace("jizo").project("aadhar-card-entity-detection")

print("Project:", project.name)
print("Classes:", project.classes)
