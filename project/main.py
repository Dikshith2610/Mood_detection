
from mood_detection import predict_mood
from chatbot import generate_chatbot_response


# ==========================================
# DISPLAY HEADER
# ==========================================

def display_header():

    print("\n========================================")
    print("   DEEP LEARNING BASED MOOD DETECTION")
    print("========================================")

    print("LSTM Mood Prediction + Gemini AI Analysis")

    print("----------------------------------------")
    print("Available moods:")
    print("Happy | Sad | Angry | Fear | Neutral")
    print("----------------------------------------")

    print("Enter 'exit' to close the application.")


# ==========================================
# PROCESS USER MESSAGE
# ==========================================

def process_message(message):

    try:

        # STEP 1: LSTM MOOD PREDICTION

        print("\n[1] ANALYZING MESSAGE USING LSTM...")

        mood, confidence, probabilities = predict_mood(message)

        print("\n========== MOOD DETECTION ==========")

        print("Original message:", message)

        print("Predicted mood:", mood)

        print("Confidence score:", round(confidence, 2), "%")

        print("\nAll mood probabilities:")

        for mood_name, probability in probabilities.items():

            print(f"{mood_name}: {probability}%")

        print("====================================")


        # STEP 2: GEMINI AI ANALYSIS

        print("\n[2] ANALYZING MESSAGE USING GEMINI AI...")

        result = generate_chatbot_response(
            message,
            mood,
            confidence
        )

        print("\n========== GEMINI AI ANALYSIS ==========")

        print(result)

        print("========================================")


    except ValueError as error:

        print("\nInput Error:", error)

    except Exception as error:

        print("\nAn unexpected error occurred:", error)


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    display_header()

    while True:

        try:

            message = input("\nEnter a message: ").strip()

            if message.lower() == "exit":

                print("\nThank you for using Mood Detection System!")

                break

            if not message:

                print("Error: Message cannot be empty.")

                continue

            process_message(message)

        except KeyboardInterrupt:

            print("\n\nApplication stopped by user.")

            break

        except Exception as error:

            print("\nApplication Error:", error)


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    main()
