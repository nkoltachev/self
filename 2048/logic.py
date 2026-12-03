import random 

def start(): 
    mat = [] 
    for i in range(4): 
        mat.append([0] * 4)

    print("Commands are as follows : ")
    print("'W' or 'w' : Move Up")
    print("'S' or 's' : Move Down")
    print("'A' or 'a' : Move Left")
    print("'D' or 'd' : Move Right")

    return mat

def findEmpty(mat): 
    ''' find the first empty (0) cell in grid '''

    if 0 in mat: 
        return 

def main(): 
    if __name__ == "__main__": 
        main()