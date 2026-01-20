# from dataloaders.mnist_loader import get_mnist_dataloaders

# train_loader, val_loader, test_loader = get_mnist_dataloaders()

# print(len(train_loader.dataset))
# print(len(val_loader.dataset))
# print(len(test_loader.dataset))

# -----

from dataloaders.plant_village_loader import get_plant_village_dataloaders

def main():
    train_loader, val_loader, test_loader = get_plant_village_dataloaders()

    images, labels = next(iter(train_loader))
    print(images.shape)
    print(labels.shape)

if __name__ == "__main__":
    main()

