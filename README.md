# AI 생성 텍스트 판별 (데이콘 · SW중심대학 디지털 경진대회 2025)

사람이 쓴 글과 AI가 생성한 글을 **문단 단위**로 가려내는 이진 분류 과제입니다. 2025.07 팀으로 참가했습니다.

## 맡은 일
- EDA: 종결어미 · 문장부호 · 문단 길이 등 문체 통계 비교
- 토크나이저 비교 실험: KoBERT · KoRoBERTa · KR-BERT · Mecab 형태소
- 모델 학습, 앙상블 실험, 보고서 작성

## 접근
1. **문단 단위 재라벨링.** 원본은 문서 전체에 0/1 라벨이 하나만 붙어 있는데, 한 문서 안에 사람 문단과 AI 문단이 섞여 있었습니다. 문서를 문단으로 나누고 위키 원문과 Levenshtein 유사도(≥ 0.7)로 비교해 문단별 라벨을 보정했습니다.
   - 위키 원문은 대회 규정(외부 데이터)에 걸릴 수 있어 최종 제출에는 쓰지 않고 분석에만 썼습니다.
2. **불균형 대응.** 사람 89,177 : AI 7,995 (약 11:1)입니다.
   - undersampling은 F1이 크게 떨어졌습니다.
   - 그래서 class weight / `pos_weight`를 기본으로 하고, 로컬 LLM으로 ko→en→ko 역번역 증강을 추가했습니다.
3. **특성.** 문체 통계 특성과 KoBERT · KoRoBERTa CLS 임베딩(PCA / SVD로 32~64차원)을 이어 붙여 XGBoost · LightGBM에 넣었습니다.
4. **모델.** 토크나이저별 fine-tuning을 비교하고, 트리 모델과 Transformer 출력을 stacking으로 묶었습니다.

## 결과 (검증셋, 보고서 기준)
| 단계 | F1 |
|---|---|
| LightGBM 단일 | 0.746 |
| XGB + LightGBM stacking (meta: XGBoost) | 0.750 |
| KoBERT 5-fold | 0.742 |
| **최종 모델** | **0.925** (Accuracy 0.929, Precision 0.930, Recall 0.920) |

자세한 실험 과정과 시행착오는 `report/AI_텍스트_판별_보고서.docx`에 있습니다.

## 노트북
Colab에서 실행했고, 데이터는 Google Drive(`/content/drive/MyDrive`)에 두는 구조입니다. 대회 데이터는 저장소에 넣지 않았습니다.

| 파일 | 내용 |
|---|---|
| `01_wiki_paragraph_matching` | 문단 분할, 위키 문단 매칭으로 라벨 보정 (배치 처리) |
| `02_paragraph_label_merge` | 배치 결과 병합, 최종 문단 라벨 생성 |
| `03_tokenize_kobert_koroberta_mecab` | 토크나이저별 토큰화 결과 저장 |
| `04_tokenizer_model_comparison` | KoBERT · KoRoBERTa · KR-BERT fine-tuning 비교 |
| `05_mecab_morpheme_stats` | 형태소 기반 문체 통계 |
| `06_morpheme_embedding_roberta` | 형태소 입력 + RoBERTa 분류 |
| `07_kobert_finetune` | KoBERT fine-tuning, 제출 파일 생성 |
| `08_roberta_plus_style_features_xgb` | RoBERTa 임베딩 + 문체 특성 → XGBoost |
| `09_embedding_feature_fusion_pca` | 여러 임베딩 결합 + PCA |
| `10_submission_ensemble` | 제출 결과 앙상블 |
