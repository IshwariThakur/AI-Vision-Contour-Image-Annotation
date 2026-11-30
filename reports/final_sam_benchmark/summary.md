# SAM prompted-segmentation benchmark

Simulated user prompts placed from reference masks (interior point, reference box, corrective clicks). Assisted segmentation, not automatic detection.

Model: SAM vit_b (sam_vit_b_01ec64.pth sha256:ec2df6273261), device: cpu. Images: 50, objects: 102. Skipped: none.

| prompt / view | n | mean IoU | median IoU | mean Dice |
|---|---|---|---|---|
| box/enhanced | 102 | 0.672 | 0.714 | 0.785 |
| box/raw | 102 | 0.655 | 0.685 | 0.771 |
| point/enhanced | 102 | 0.447 | 0.454 | 0.553 |
| point/raw | 102 | 0.472 | 0.502 | 0.583 |

| view | mean NoC@85 | reached 85 % | mean NoC@90 | reached 90 % | mean IoU after click 1..N |
|---|---|---|---|---|---|
| raw | 4.069 | 34.3% | 4.559 | 19.6% | 0.472, 0.612, 0.663, 0.710, 0.743 |
| enhanced | 3.961 | 38.2% | 4.569 | 19.6% | 0.447, 0.611, 0.676, 0.725, 0.756 |

NoC counts a failure to reach the threshold as 5 clicks.

Mean IoU per category:

| category | n | box/enhanced | box/raw | point/enhanced | point/raw |
|---|---|---|---|---|---|
| animal_crab | 2 | 0.766 | 0.713 | 0.532 | 0.532 |
| animal_eel | 4 | 0.607 | 0.572 | 0.482 | 0.529 |
| animal_etc | 3 | 0.701 | 0.742 | 0.505 | 0.709 |
| animal_fish | 5 | 0.608 | 0.594 | 0.504 | 0.479 |
| animal_starfish | 15 | 0.383 | 0.371 | 0.150 | 0.149 |
| plant | 5 | 0.653 | 0.615 | 0.564 | 0.575 |
| rov | 25 | 0.694 | 0.713 | 0.410 | 0.431 |
| trash_bag | 3 | 0.685 | 0.603 | 0.443 | 0.431 |
| trash_branch | 8 | 0.821 | 0.799 | 0.727 | 0.705 |
| trash_can | 6 | 0.777 | 0.774 | 0.568 | 0.568 |
| trash_container | 2 | 0.853 | 0.869 | 0.869 | 0.872 |
| trash_cup | 1 | 0.902 | 0.912 | 0.907 | 0.911 |
| trash_net | 1 | 0.486 | 0.078 | 0.058 | 0.058 |
| trash_pipe | 2 | 0.706 | 0.690 | 0.624 | 0.631 |
| trash_snack_wrapper | 1 | 0.769 | 0.743 | 0.189 | 0.176 |
| trash_unknown_instance | 18 | 0.765 | 0.724 | 0.470 | 0.559 |
| trash_wreckage | 1 | 0.736 | 0.670 | 0.029 | 0.023 |

Timing on this machine (ms): image encoder raw: mean 7365.6755, enhanced: mean 7196.1204; prompt decoder: mean 55.5686
