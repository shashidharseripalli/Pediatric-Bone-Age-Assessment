# Data directory

Place licensed, de-identified research images and labels here locally. Do not commit patient radiographs, identifiers, DICOM headers containing PHI, model checkpoints, or private clinical records.

Expected training CSV columns: `image` (filename relative to image directory) and `bone_age` (expert-annotated bone age in years).
