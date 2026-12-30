# Purpose
This repository acts as a centralized place to put some of the helper scripts used in the project as well as contains the framework for the centralized Streamlit app that was going to be used to manage the project from weight estimation to model training and storage, but this was never fully realized. 

Inside of the src folder are some helper scripts used in visualizing images like rgb_thermal_sync_viewer3 which places rgb images next to thermal ones simultaneously for inspection, and thermal_to_png which converts the .npy thermal files into inferno colour mapped png files. 

Refer to individual files to learn more about them. 

# Branches
As of 30/12/2026 there are three additional branches existing within this repo. They are briefly described below

mtufail-weight-development - A branch created by Dr. Tufail that was used to store additional scripts and code for use in the weight estimation algorithm.

newDLCproject - A branch created by Jake that was used to experiment with DLC dataset version control to be possibly implemented into the project to help manage created datasets used in model training, validation, and testing. This allowed for DVC to be initialized in the main branch and no longer remains relevant to further development.

weightEstimation - An old branch created by Jake as I tinkered with solutions to the weight estimation feature present within the Streamlit app also stored in this repo. The solutions I had attempted were not further pursued and other avenues of weight estimation were followed, making this branch largely irrelevant to further development, except for that it has features to allow for .raw files to be uploaded into the weight estimation page. 



JT 30/12/2026 - Almost everything below that has to do with the Streamlit app is unfinished and unused with the MongoDB not even having been set up at all. So while the app can be launched many of the features do not work as intented or are absent.

# Purpose
This is a project that aims to help manage, train models and annotate images.

## Default ports
 - mongo(database) = 27017
 - pig-sorting-api(backend) = 8001
 - (Not used) LabelStudio(annotation) = 8080
 - (Not used, was originally for interacting with NVRs) data-intake(data ingestion) = 8301
 - model-training = 8401
 - pig-sorting-streamlit(frontend) = 8501
 - model-deploy = 8601
 - (This and the following two will be used in the future; will be needed during inference on live images) deep-stream(app) = 8701
 - deep-stream(rtsp output WIP) = 8554
 - (Support container for displaying the NVR data) data-stream(WIP) = 8801

# What it does, break down of components
## data-intake (Not fully implemented)
The data-intake container's purpose is to ingest data from sensors and the nvr. <br>
It then does some level of processing like ensuring that all of the meta data is correct.<br>
It will then store the meta data in the MongoDB and the images and videos in data/images and data/videos.<br>

### Troubleshooting 
wsse error: If you have an error that has someting to do with the wsse times not being correct then you should:<br>
Ensure you are on the same network and as the NVR and enter the ip into your browser.<br>
Then login with the NVR credentials.<br>
Select System.<br>
Select Date&Time<br>
Make sure the timzone is correct.<br>
Select Sync PC.<br>
Then click apply.<br>

## data-processor (Not yet implemented)
Potentially for data pre-processing, e.g., we could filter out the partially visible pigs, before sending the cropped images with the primary pig to the deep_lab_cut models.

## data-stream (WIP)
This container will take in a rtsp stream and output an mjpeg stream for easier consumption by the streamlit frontend

## deep-stream (Not fully implemented yet)
This container takes in a rtsp stream perform some inference on it and save the video to a file.<br>
Currently has some weird behaviour, in order to properly save the file so you can view it you must <br>
properly end the stream, easiest way that I have found was to switch my internet connection so that it <br>
drops. It will also currently overwrite the video file.<br>
TODO: 
 - Make it stream out an rtsp stream that will hook into datastream.
 - Ensure that you can add multiple rtsp streams. 
 - Potentailly add some logging to mongoDB.
 - Add secondary inference engines.
 - Add trackers for the objects detected in inference.

## deployment (Not yet implemented)
This module will likely handle any deployment configuration when sending things to the cloud (e.g., AWS, Google Cloud, or Microsoft Azure)..

## LabelStudio (Not fully implemented)
We are using this as our primary annotation software. <br>
It will take the data from our MongoDB and then output the annotations to data/label-studio-data right now. <br>
The interface can be accessed at localhost:8080<br>

We could use Digital Sreeni also.

TODO: 
 - Make it export properly to the processed folder.

When mounting any folder you will need to change the ownership to 1001.<br>
There are currently two folders which this should be run on.<br>

```bash
sudo chown 1001 /data/label-studio-data
```

```bash
sudo chown 1001 processed
```

## model-deploy (WIP)
Loads the models trained by the model training container and will allow the user to upload an image and perform inference with the selected model.<br>
Currently has the ability to dynamically select the confidence threshold.<br>
All models you wish to deploy must be stored in the /models folder. <br>
For YOLO models it may look like this: models/YOLO/my_project/run009/weights/best.pt <br>
The important part being that the final file is a .pt model. <br>
For DeepLabCut models the file paths should look something like this: models/DeepLabCut/PorkAnalysis-WG-2025-12-10/config.yaml <br>
It is important that it goes models/DeepLabCut/*your folders <br>
This helps with the descion making process. <br>

TODO:
 - Might want to change it to use a triton inference server.


## model-training (Not fully implemented)
This will handle the training and evaluation of the models.

What it requires: 
 - A path to the model. If you put in any of the standard yolo models it will download them for you. For example yolo11n.pt
 - A path to the dataset. Specfically the .yaml file. Must be accesible inside of the docker container. Will auto find if placed in data/processed and should be a .zip folder currently.
 - A project name. this will be the top level folder.
 - A run name. This will be for the specific run in the project.
It will save the run and the models in the model folder. This will also have all of the validation metrics.<br>
It will send the metrics to pig-sorting-api which will log the data in mongoDB.<br>

TODO: 
 - Make sure that all training parameters are saved with the run.

### Setup for GPU support REQUIRED!!!
Follow this guide for setting up gpu access https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html

This will allow the container access to the gpu.

## pig-sorting-api(Not fully implemented)
This is our primairy backend for our services and will handle routing between all of the different modules. It's primary role will be to handle routing data from the frontend to the different modules. And from the different modules to the database.


## pig-sorting-streamlit(Not fully implemented)
This will be our primairy frontend and will allow the user to interact with our system.
TODO:
 - It will allow the user to query our MongoDB and generate graphs etc...
 - It will also have some way to talk to the data-intake module to schedule pictures, videos etc...
 - Add some form of authentication and authorization to limit user access.

Current pages:
 - DataBaseView:
    - Allows the user to see the captured images and the metadata
 - DeepStreamView:
    - (WIP) Will allow the user to add extra rtsp sources and should also allow the user to see the output stream
 - ModelDeployView:
    - Has options to select trained models and perform inference with it.
 - ModelTrainView:
    - Allows the user to configure some training parameters(should be increased later), and select datasets, base model to train from, and displays some of the training data in realtime.

## workflow(Not yet implemented)
Some form of automated testing and ci/cd.

# Requirements
An nvidia gpu, and about 16 gb of ram.
Should be all handled by running:
```bash
sudo docker compose up --build

Requires opencv-python==4.10.0.84. Newer versions will cause timeout error.

You may have issues running some containers as they have some variation of:
```bash
COPY ./packages /app/packages 

RUN pip install --no-index --find-links=/app/packages -r requirements.txt --verbose 
```
This is done to reduce how much bandwidth is used if rebuilding often.

You can run this inside the correct folder to fix that issue or switch the pip install command to download instead:<br>
example: inside of src/pig-sorting-api<br>
```bash
pip download -r requirements.txt -d ./packages
```
# Setup
For running Label Studio you will need to run when inside src in terminal:
```bash
sudo chown -R 1001:1001 ../data/label-studio-data
```
This will allow the container to write to the folder.

After that run 

```bash
sudo docker compose up --build
```

May also require the user to allow legacy tokens to allow exporting with images.

# secrets
In order for everything to start up and work correctly you will need to create a .env file inside of src.<br>
The inside of the .env file should look something like this.<br>

```bash
MONGO_INITDB_ROOT_USERNAME=yourUsername
MONGO_INITDB_ROOT_PASSWORD=yourPassword

LABEL_STUDIO_USERNAME=your@gmail.com
LABEL_STUDIO_PASSWORD=yourOtherPassword

NVR_USERNAME=theUserNameForTheNvr
NVR_PASSWORD=thePasswordToTheNvr
NVR_IP=192.168.1.5
NVR_PORT=554
```
The other secret file goes in src/pig-sorting-api/.streamlit/secrets.toml
And it should look like this.
```bash
[mongo]
host = "mongo"
port = 27017
username = "yourMongoUserName"
password = "yourMongoPassword"
```


