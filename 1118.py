import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import torch
import torch.nn as nn  # 신경망 구축
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


# 이후에 데이터 다운로드 코드 실행
# 예: torchvision.datasets.MNIST(...)

BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 10
NUM_CLASSES = 10

device = torch.device('cuda:0'if torch.cuda.is_available() else "cpu")
print(f"사용장치: {device}")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

])

train_dataset = datasets.CIFAR10(root='./data',train=True,download=True, transform=transform)

test_dataset = datasets.CIFAR10(root='./data',train= False, download=True,transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle= True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

classes = ('plane','car','bird','cat','deer','dog','frog','horse','ship','truck')

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN,self).__init__()

        self.conv1 = nn.Conv2d(3,6,5)

        self.pool = nn.MaxPool2d(2,2)

        self.conv2 = nn.Conv2d(6,16,5)

        #완전연결계층
        self.fc1 = nn.Linear(16*5*5,120)
        self.fc2 = nn.Linear(120,84)
        self.fc3 = nn.Linear(84,NUM_CLASSES)

def forward(self,x):
    x = self.pool(F.relu(self.conv1(x)))
    x = self.pool(F.relu(self.conv2(x)))

    x = torch.flatten(x,1)

    x = F.relu(self.fc1(x))
    x = F.relu(self.fc2(x))
    x = self.fc3(x)
    return x
net = SimpleCNN().to(device)

criterion = nn.CrossEntropyLoss()

optimzer = optim.SGD(net.parameters(),lr=LEARNING_RATE,momentum=0.9)

print("\n--- 모델 학습 시작---")
for epoch in range(EPOCHS):
    running_loss = 0.0
    for i, data in enumerate(train_loader,0):
        inputs,labels = data[0].to(device), data[1].to(device)

        optimizer.zero_grad()

        outputs = net(inputs)
        loss = criterion(outputs,labels)

        loss.backward()

        optimzer.step()

        running_loss += loss.item()
        if i % 2000 == 1999:
            print(f'[{epoch+1},{i+1:5d}] loss:{running_loss/2000:.2f}')
            running_loss = 0
print('---학습종료---')

net.eval()
correct =0
total = 0

with torch.no_grad():
    for data in test_loader:
        images, labels = data[0].to(device), data[1].to(device)
        outputs = net(images)

        _, predicted = torch.max(outputs.data,1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100* correct / total
print(f'\n 테스트 데이터셋에서 모델의 정확도: {accuracy:.2f}%')
best_accuracy = 0.0 

# ... (for loop 안에서 학습 및 평가 후) ...

# [자동화] 성능이 갱신될 때만 모델 파일로 저장 (.pth)
if accuracy > best_accuracy:
    best_accuracy = accuracy
    torch.save(net.state_dict(), 'best_model.pth')
    print(f"--> 최고 기록 갱신! ({accuracy:.2f}%) 모델 저장 완료.")


        