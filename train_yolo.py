from ultralytics import YOLO
from infer_yolo import YOLOMultiLabelClassifier
from create_data_yolo import get_final_spectrogram_shape, get_model_input_shape
import os
import json
import yaml
import torch


pretrained = "yolo11n.pt"
#transfer_Learning from fish YOLO
#pretrained = "final_model_Huang_et_al_2024/weights/best.pt"

if __name__ == '__main__':
    # Load parameters from data.yaml
    with open('data.yaml', 'r') as file:
        config = yaml.safe_load(file)
    
    seg_dur_s = config['segment_duration']
    nfft = config['nfft']
    hoplength = config['hoplength']
    sample_rate = config['sample_rate']
    frequency_limit_Hz = config['frequencylimit_Hz']
    device = 0 if torch.cuda.is_available() else 'cpu'
    workers = min(8, os.cpu_count() or 1)
    
    threshold_val_path = "./data/train/list.txt"
    assert os.path.exists(threshold_val_path), f"Path {threshold_val_path} does not exist"
    train_path = "runs/detect/train"
    if os.path.exists(train_path):
        train_path1 = train_path
        for i in range(2, 11):
            train_path = train_path1 + str(i)
            if not os.path.exists(train_path):
                break

    print(f"Training in {train_path}.")
    # exit()

    augmentations = {
        #"shear":20,
        "translate": 0,
        "scale": 0,
        "hsv_h": 0,
        "hsv_s": 0.25,
        "erasing":0.25,
        "mixup":0.25,
    }
    
    final_height, final_width = get_final_spectrogram_shape(
        seg_dur_s,
        n_fft=nfft,
        hop_length=hoplength,
        frequency_limit_Hz=frequency_limit_Hz,
        sample_rate_hz=sample_rate,
    )
    model_height, model_width = get_model_input_shape(
        seg_dur_s,
        n_fft=nfft,
        hop_length=hoplength,
        frequency_limit_Hz=frequency_limit_Hz,
        sample_rate_hz=sample_rate,
    )
    imgsz = (int(model_width), int(model_height))  # (width, height) format for YOLO
    
    print(f"\n{'='*70}")
    print(f"TRAINING IMAGE SIZE CONFIGURATION")
    print(f"{'='*70}")
    print(f"Spectrogram parameters:")
    print(f"  Segment duration: {seg_dur_s}s")
    print(f"  Sample rate: {sample_rate} Hz")
    print(f"  FFT size: {nfft}")
    print(f"  Hop length: {hoplength}")
    print(f"  Frequency limit: {frequency_limit_Hz} Hz")
    print(f"  Final saved spectrogram: {final_width} × {final_height} (width × height)")
    print(f"\nCalculated training image size: {imgsz[0]} × {imgsz[1]} (width × height)")
    print(f"Both dimensions are multiples of 32: {imgsz[0] % 32 == 0 and imgsz[1] % 32 == 0} ✓")
    print(f"{'='*70}\n")
    
    model = YOLO(pretrained)
    model.train(
        data='data.yaml',
        epochs=100,
        patience=20,
        device=device,
        plots=True,
        imgsz=imgsz,
        workers=workers,
        batch=-1,
        amp=True, #true
        cache='disk',
        **augmentations,
    )

    run_dir = str(model.trainer.save_dir) if getattr(model, 'trainer', None) is not None else train_path
    run_weights_dir = os.path.join(run_dir, "weights")
    print(f"Training outputs kept in: {run_dir}")
    
    # # Resume training
    #model = YOLO(f"{train_path}/weights/last.pt")  # load a partially trained model
    #results = model.train(resume=True)

    print("Calculating optimal classification thresholds for best model...")
    print(f"Using spectrogram size for classifier: {int(final_width)} × {int(final_height)} (width × height)")
    model = YOLOMultiLabelClassifier(run_weights_dir, device=device, thresholds=threshold_val_path, ImagesizeFreq=int(final_height), ImagesizeTime=int(final_width))
    print("Saving optimal thresholds")
    with open(os.path.join(run_weights_dir, "thresholds.json"), 'w') as f:
        json.dump(model.thresholds, f)
