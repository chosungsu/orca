# Meta R-CNN 환경 구축 및 학습 가이드 (CPU/Docker)

이 문서는 Meta R-CNN의 CPU 환경 구축 과정과 도커 컨테이너 내부에서 111종 커스텀 데이터셋으로 학습을 진행하기 위한 모든 정보를 포함합니다.

## 1. 도커 이미지 빌드 및 실행

### 이미지 빌드 (호스트 터미널)
```bash
docker build -t metarcnn-cpu /mnt/d/Downloads/VISION-plj/NOVA-plj/nova/MetaR-CNN
```

### 컨테이너 실행 (호스트 터미널)
실제 데이터가 위치한 경로(`data/VOCdevkit/VOC2007`)를 컨테이너의 데이터 폴더로 마운트합니다.
```bash
docker run -it -v /mnt/d/Downloads/VISION-plj/NOVA-plj/data/VOCdevkit/VOC2007:/workspace/data/VOCdevkit2007 metarcnn-cpu /bin/bash
```

---

## 2. 데이터셋 및 클래스 설정

### 필수 디렉토리 생성
```bash
mkdir -p /workspace/data/cache /workspace/data/pretrained_model /workspace/data/VOCdevkit2007/ImageSets/Main
```

### 이미지 리스트(Split) 파일 생성
마운트된 데이터 폴더 내의 `JPEGImages`에서 파일명을 추출합니다.
```bash
find /workspace/data/VOCdevkit2007/JPEGImages/ -name "*.jpg" -exec basename {} .jpg \; > /workspace/data/VOCdevkit2007/ImageSets/Main/train_first_split.txt
cp /workspace/data/VOCdevkit2007/ImageSets/Main/train_first_split.txt /workspace/data/VOCdevkit2007/ImageSets/Main/test.txt
```

### 최종 클래스 리스트 (111종)
`lib/model/utils/config.py`에 적용된 전체 목록입니다. (이미 background 포함)
```python
ALLCLASSES_FIRST = [
    '__background__', 'TAMS zero 오렌지 pet', 'tealog 납작 복숭아 아이스티 제로', '게토레이 레몬향', 
    '게토레이블루', '곰표 오리지널 나쵸', '기네스 extra stout dark lively', '기린 이치방', 
    '까르보 불닭볶음면', '까스활명수', '깨끗한나라 휴지 2개', '깨끗한나라 휴지 촉앤감케어', 
    '남양 맛있는 두유 gt', '내커피색깔은블랙', '농심 사리곰탕 큰사발면', '농심 신라면 컵 6개입', 
    '농심 신볶게티', '농심 오징어짬뽕 컵', '농심 오징어짬뽕 큰사발면', '농심 육개장 큰사발면', 
    '농심 직화쌀짬뽕 컵', '농심 튀김우동 컵', '농심 튀김우동 큰사발면', '나무야나무야 클린3겹 24롤', 
    '닥터유 단백질 초코', '롤티슈 득템', '롯데 수박바 에이드', '롯데 칠성 사이다 캔', 
    '마스터 바닐라블랙 pet', '말표 맥주 캔', '맥심 에스프레소 top 마스터 라떼 캔', '맥콜 제로', 
    '메밀 비빔막국수', '몽실몽실 복숭아 아이스티', '미닛메이드 오렌지', '밀키스 캔', 
    '박카스 디카페', '박카스f', '볶음 간짬뽕 큰컵', '불닭볶음면 할라피뇨치즈', 
    '불닭볶음면 화끈한매운맛', '비락 식혜 pet', '비상대책 숙취해소', '뽀로로 딸기맛 pet', 
    '삼양 나가사끼 짬뽕 큰컵', '상큼달콤 요걸리', '서든어택 펑 캔', '생생우동면', 
    '속청 쿨', '솔의눈 pet', '스낵면', '스위트 아메리카노', '신라면 컵 15개입', 
    '아이스헤이즐넛향', '알로에베라킹 프리미엄 제로', '얼큰 유부우동 한그릇', 
    '오뚜기 육개장 big', '오뚜기 열 참깨라면', '오뚜기 진라면 매운맛', 
    '오뚜기 컵누들 매콤한 맛', '오뚜기 콕콕콕 마요짜장볶이', '오뚜기 콕콕콕 스파게티 용기면', 
    '오뚜기 콕콕콕 치즈볶이', '우산 블랙', '우산 화이트', '웅진 초록매실', 
    '웅진 행복가득세트', '월매 쌀막걸리', '웰치스 그레이프맛', '조지아 맥스 캔', 
    '종근당 산에는 삼', '진로 zero sugar', '진로 토닉 제로', '짜파게티 큰사발면', 
    '짜파구리 매운맛', '참이슬 fresh', '청하_연하늘색', '청하_진파랑색', 
    '초코에몽 드링크 ice', '초코칩쿠키', '치킨커리 우동', '칸타타 스위트 아메리카노 캔', 
    '칸타타 아이스 블랙커피', '칸타타 아이스 스위트 아메리카노', '칸타타 카라멜마키아토', 
    '컨디션 lady', '코카콜라', '코카콜라 zero sugar 라임맛', '코카콜라 오리지널 pet', 
    '코카콜라제로', '콘소메맛 팝콘', '콘트라베이스 black_shot', '크루저 블루베리 병', 
    '크리넥스 안심 키친타월', '탐스제로레몬', '파울라너 뮌헨라거 캔', '파울라너 바이스비어 캔', 
    '팔도 김치 도시락', '팔도 왕뚜껑', '팔도 짬뽕 왕뚜껑', '팔도비빔면 컵', 
    '펩시 콜라 캔', '포도 봉봉', '포카리스웨트 pet', '프레첼 갈릭버터맛', 
    '프레첼 체다치즈맛', '필스너우르켈캔', '하늘보리 pet', '하이트 extra cold 캔', 
    '하이트 제로 논알콜 캔', '후루룩 쌀국수 미역국'
]
```

---

## 3. 학습 및 실행

### Scratch 학습 설정 (사전 학습 가중치 제외)
```bash
sed -i 's/state_dict = torch.load(self.model_path)/print("No pretrained model") #/g' /workspace/lib/model/faster_rcnn/resnet.py
sed -i 's/resnet.load_state_dict/#resnet.load_state_dict/g' /workspace/lib/model/faster_rcnn/resnet.py
```

### 실행 명령어
```bash
export PYTHONPATH=$PYTHONPATH:/workspace/lib
python train_metarcnn.py --dataset voc_2007_trainval --net res50 --epochs 10 --bs 1 --nw 0 --cuda False
```
