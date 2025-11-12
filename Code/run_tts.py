# pip install pygame gTTS
from gtts import gTTS
import pygame

Input_text= input('enter your text :',  )
tts = gTTS(Input_text, lang="en")
file_path = "hello.mp3"
tts.save(file_path)

pygame.mixer.init()
pygame.mixer.music.load(file_path)
pygame.mixer.music.play()

# Wait until finished
while pygame.mixer.music.get_busy():
    pygame.time.Clock().tick(10)



