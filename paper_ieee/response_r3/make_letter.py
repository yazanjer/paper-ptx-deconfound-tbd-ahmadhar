import docx, copy, sys
from docx.shared import Pt
src, out = sys.argv[1], sys.argv[2]
d = docx.Document(src)
P = d.paragraphs
TITLE = ("Adversarial Deconfounding With Pseudo Device Labels Does Not Reduce Device-Associated Bias in Pneumothorax "
         "Detection: A Pre-Registered, Multi-Seed External Evaluation of Twelve Models")
def settext(p, text, bold_prefix=None):
    for r in p.runs[1:]: r._element.getparent().remove(r._element)
    if not p.runs: p.add_run("")
    p.runs[0].text = ""
    if bold_prefix:
        p.runs[0].text = bold_prefix; p.runs[0].bold = True
        r = p.add_run(text); r.bold = False
    else:
        p.runs[0].text = text
settext(P[0], " Access-2026-62056", "Original Manuscript ID:")
settext(P[1], " “" + TITLE + "”", "Original Article Title:")
settext(P[11], P[11].text)  # keep template sentence
ia=next(i for i,p in enumerate(P) if p.text.startswith("<author name>")); settext(P[ia], "Salwa Khalid Abdulateef et al.")
# remove template concern blocks (from first 'Reviewer#1, Concern' to before the final Note)
start = next(i for i,p in enumerate(P) if p.text.startswith("Reviewer#1, Concern # 1"))
note = next(i for i,p in enumerate(P) if p.text.startswith("Note: References"))
anchor = P[start]
body = anchor._element.getparent()
for p in P[start:note]:
    if p is not anchor: p._element.getparent().remove(p._element)

def para_before(ref, text="", bold=None, italic=False):
    newp = copy.deepcopy(ref._element)
    ref._element.addprevious(newp)
    p = docx.text.paragraph.Paragraph(newp, ref._parent)
    for r in list(p.runs): r._element.getparent().remove(r._element)
    if bold:
        r = p.add_run(bold); r.bold = True
    r = p.add_run(text); r.italic = italic
    return p

intro = ("We thank the Associate Editor for reconsidering the decision and allowing this resubmission, and both reviewers for their "
 "careful reading across the review rounds. Each concern is answered below with (a) the reviewer’s concern, (b) our response "
 "and (c) the action taken. In the highlighted PDF, added text is shown in blue (underlined) and removed text in red strikeout, "
 "relative to the version reviewed in the previous round; page numbers below refer to that highlighted PDF. Reference numbers "
 "after [36] have shifted by three because three references were added to the Related Work section. The revised title is "
 "“Adversarial Deconfounding With Pseudo Device Labels Failed to Demonstrate a Reduction in Device-Associated Bias in "
 "Pneumothorax Detection: A Multi-Seed External Evaluation of Twelve Models Under a Protocol Frozen in a Public Code Repository.”")
para_before(anchor, intro)
para_before(anchor, "")

C = []
C.append(("Reviewer#1, Concern # 1: ", "Although the revised manuscript includes a pre-registration record, the Git commit timestamps lack independent third-party verification; therefore, it is advised to exercise caution when using the term \"pre-registered.\"",
 "We agree. Commit times are set by the committing computer, so the repository record documents the order of events but is not verified by an independent registry. Reviewer 2 raised the same point, and we have removed the term throughout.",
 "We removed “Pre-Registered” from the title, the running head and the keywords (p. 1). The title now reads “… Under a Protocol Frozen in a Public Code Repository.” Section III-A is retitled “Study design and protocol registration” and now states (p. 4): “Because this record is not verified by an independent registry, the protocol is not described as pre-registered in the sense of a public registry; in this paper, ‘pre-specified’ denotes an analysis fixed in this repository-registered protocol before the external sets were opened.” All other uses of “pre-registration”/“pre-registered” (Introduction, Table 1, Fig. 1, the Statistical analysis paragraph, “Value of the frozen protocol”, Data availability and “Deviations from the protocol”) were changed to “protocol frozen before external testing” or “pre-specified”. The SHA-256 digest of the frozen protocol and the full commit record remain in the Appendix."))
C.append(("Reviewer#1, Concern # 2: ", "In the SIIM-ACR dataset, 83% of the mapped internal test images exhibit patient-level overlap. It is recommended to re-perform patient-level data partitioning and model training.",
 "We agree that this overlap matters; we identified and quantified it ourselves in the previous revision. A patient-level re-partition of SIIM-ACR is, however, not feasible. SIIM-ACR releases no patient identifier. Patient identity can be recovered only by perceptual-hash matching to NEATX-annotated ChestX-ray14 images, and this succeeds for 2,564 of the 10,675 images (24%). The remaining 76% cannot be grouped by patient, so any re-split would still contain overlap of unknown size. In addition, retraining after the external test sets had been opened would replace the frozen protocol with a design chosen after its results were known, which would remove the safeguard on which the study rests. The overlap affects the SIIM-ACR internal estimates and the validation data used for checkpoint selection. The manuscript therefore treats the internal results as in-distribution performance, not evidence of generalisation (Section V). Its effect on the external evaluation is measured directly. Excluding the 75 NIH test images of the 46 patients with mapped SIIM-ACR development images (Table 8, p. 14), the proposed model’s device–device-absent AUROC gap remained the largest of the twelve configurations (0.286, 95% CI 0.107–0.462). The gap remained clearly positive for eight configurations, and the manuscript restricts the corresponding claims to those eight.",
 "We added an explanation to Section III-D (p. 6): “A patient-grouped re-partition of SIIM-ACR with retraining was not possible: patients can be identified for only 24% of its images (2,564 of 10,675), so the remaining images cannot be grouped by patient, and any retraining after the external sets had been opened would have replaced the frozen protocol with a design chosen after its results were known. The overlap therefore affects the internal estimates and the data used for checkpoint selection and thresholding; its effect on the external evaluation is estimated directly by a sensitivity analysis that excludes the 75 NIH test images.” The Conclusion (p. 25) now names development data with patient identifiers, so that splits can be grouped by patient, as a requirement for future work. The limitation also remains in the Limitations paragraph."))
C.append(("Reviewer#1, Concern # 3: ", "After excluding the identified overlapping patients, Table 8 contains only 19 positive samples of pneumothorax without medical devices. It is recommended to incorporate a truly independent external validation cohort.",
 "We agree that a larger, independent cohort would be valuable, and the manuscript states this as its main limitation. The device-stratified endpoints need three things together: human device annotations, device-absent pneumothorax positives, and patient independence from ChestX-ray14. No public cohort with all three was available to us. CANDID-PTX, the planned source of chest-tube labels, has been unavailable outside Health New Zealand since February 2024 (Section I). PTX-498, our secondary external set, comes from three hospitals but contains only positives and no device labels, so it supports the sensitivity and segmentation endpoints only. The 19-positive subset in Table 8 is a sensitivity analysis. The primary analysis uses 36 device-absent positives, and all estimates are given with confidence intervals. The manuscript claims neither superiority nor equivalence on this endpoint, and explicitly says that the endpoint cannot separate the models in the subset.",
 "In Section IV-E (p. 14) we added the role and limits of PTX-498 and name PadChest [71], which provides report-derived labels for both pneumothorax and chest drain tubes, as a candidate cohort for a device-stratified external evaluation. The Limitations paragraph keeps the statement that a larger external cohort with device-absent positives is required. The Conclusion (p. 25) lists larger external cohorts with device-absent positives among the requirements for future work."))
C.append(("Reviewer#1, Concern # 4: ", "The validation set contains only 32 positive samples without medical devices. It is suggested to refine the model checkpoint selection strategy to mitigate selection bias arising from the small sample size.",
 "We agree that the criterion is coarse, and the manuscript quantifies this (Section IV-G, “Stability of checkpoint selection”). The selected epoch was often within one validation case of other epochs. Selection by validation AUROC would have chosen the same epoch in only 3 of 54 runs. The selected validation value was not associated with NIH device-absent AUROC (ρ = −0.25, p = 0.07). The selection rule was fixed in the protocol before training. Applying a different rule now would mean re-selecting among epochs whose checkpoints were not retained, and the choice would be post hoc. Two features of the analysis limit the effect of noisy selection. Every reported estimate averages 3–5 independently selected checkpoints per configuration. The two-stage bootstrap also resamples these seeds, so selection variability is carried into the reported confidence intervals. A systematic bias of the criterion is not removed by this, and the manuscript says so.",
 "We added to Section IV-G (p. 16): “Every reported estimate averages the scores of the 3–5 independently selected checkpoints of a configuration, and the two-stage bootstrap resamples these seeds, so the variation introduced by selection on individual runs is reflected in the reported intervals; a systematic bias of the selection criterion would not be.” The Limitations paragraph states that selection on 32 device-absent validation positives was unstable. The Conclusion recommends checkpoint selection on larger, patient-independent validation sets."))
C.append(("Reviewer#1, Concern # 5: ", "The pseudo-labels for medical devices encompass a variety of devices rather than being limited to chest drains. It is recommended to include expert manual annotation for verification and to conduct subgroup analyses based on different types of medical devices.",
 "We agree that the pseudo-label covers all visible devices, and the manuscript defines it that way (Section III-E). On device-type subgroups: the NIH test positives are analysed in three groups (Fig. 5a, Section IV-D, p. 13). The groups are positives with a NEATX-annotated chest drain (n = 42), positives with another visible device but no drain (n = 18) and device-absent positives (n = 36). AUROC against all negatives was 0.990–0.999, 0.68–0.87 and 0.70–0.82, respectively. This gradient is consistent with dependence on chest drains specifically and, to a lesser extent, on other devices. Finer types (central lines, pacemakers, ECG leads) cannot be separated, because the NIH cohort’s human device annotation is binary and NEATX labels drains only. On verification: the pseudo-labels were checked against an independent human reference, the NEATX chest-drain annotations, on 2,578 SIIM-ACR images (Section IV-C). Drains were captured by the pseudo-label in 97.9% of images (95% CI 97.0–98.6%), and only 58.9% of pseudo-labelled device-bearing images had a drain. This quantifies the breadth of the label that the reviewer points out. NEATX annotations are non-expert, and an expert manual audit was not performed. We state this as a limitation rather than imply that the label was verified by experts.",
 "We added to Section IV-D (p. 13): “Finer device types (central lines, pacemakers, electrocardiogram leads) could not be separated, because the NIH cohort’s human annotation is binary (any visible device) and the NEATX labels cover chest drains only.” The Limitations paragraph states that the pseudo-labels were validated only against non-expert drain annotations and were not audited manually. The Conclusion (p. 25) now lists expert chest-tube annotations and device-type labels as requirements for future work."))
C.append(("Reviewer#1, Concern # 6 (numbered 19 in the report): ", "It is recommended to incorporate recent research on multi-scale feature extraction, structural information modeling, prompt-guided learning, and foundation models for medical image segmentation. This would strengthen the discussion regarding lesion localization, the learning of anatomical structures, and model generalization capabilities. [Five references suggested.]",
 "We agree that this literature is relevant to the segmentation-based score used in the study. We added the suggested works that bear directly on the study: multi-scale feature extraction (M2SNet), prompt-driven segmentation foundation models (Medical SAM3), and pseudo-label refinement for domain adaptation, which relates to the pseudo-labelled device attribute. We relate them to the study’s finding that accurate lesion localisation does not by itself prevent a device shortcut. LDFSAM and Semi-MedSAM address prompt-feature distillation and endoscopic segmentation. The added paragraph already covers the prompt-guided foundation-model line of work, so we did not add these two.",
 "We added a paragraph, “Segmentation networks and foundation models”, to Section II (p. 3), citing [37] (M2SNet), [38] (Medical SAM3) and [39] (progressive pseudo-label enhancement). It ends: “Accurate localisation in positives does not by itself prevent a device shortcut, because device information can still raise the score of negatives (Section IV-F). These architectures were not evaluated here; the twelve configurations include a transformer segmentation network (SegFormer-B2) and a radiology foundation encoder (RAD-DINO).”"))
C.append(("Reviewer#2, Concern # 1: ", "…the term \"Pre-Registered\" in the title may still give readers a different impression. I suggest using a more precise description of the registration procedure. In addition, the expression \"Does Not Reduce\" in the title could be replaced with \"Failed to Demonstrate a Reduction\" to better reflect the statistical findings and the uncertainty across training seeds.",
 "We agree with both suggestions and thank the reviewer for following the manuscript through every round.",
 "The title now reads “Adversarial Deconfounding With Pseudo Device Labels Failed to Demonstrate a Reduction in Device-Associated Bias in Pneumothorax Detection: A Multi-Seed External Evaluation of Twelve Models Under a Protocol Frozen in a Public Code Repository” (p. 1). The registration procedure is described precisely in Section III-A (p. 4; see our response to Reviewer 1, Concern 1). We also changed the corresponding contribution statement to “was not shown to reduce” (Section I)."))
C.append(("Reviewer#2, Concern # 2: ", "…the Zenodo DOI is still presented as a placeholder (10.5281/zenodo.XXXXXXXX). Please replace this placeholder with a valid DOI and ensure that the repository and all reported experimental files are publicly accessible.",
 "We apologise for the placeholder. The deposit of the 54 model checkpoints, with the checksum manifest and model card, has been published.",
 "The placeholder was replaced with the DOI 10.5281/zenodo.24508986 in Data and code availability (p. 26). The code repository, including its full commit history, per-image predictions, training logs and post hoc analysis outputs, is public at https://github.com/SalwaaKhaled/ptx-deconfound."))

for head, concern, resp, act in C:
    para_before(anchor, concern, bold=head, italic=True)
    para_before(anchor, resp, bold="Author response: ")
    para_before(anchor, act, bold="Author action: ")
    para_before(anchor, "")
anchor._element.getparent().remove(anchor._element)
d.save(out)
