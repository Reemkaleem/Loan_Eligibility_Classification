import sys
def format_error_message(error: Exception) -> str:
    """
    Formats detailed error message including file name and line number.

    :param error: The original exception
    :return: A formatted string with file, line, and error message
    """
    exc_type, exc_value, exc_tb = sys.exc_info()

    if exc_tb is not None:
        file_name = exc_tb.tb_frame.f_code.co_filename
        line_number = exc_tb.tb_lineno
        return f"Error occurred in script [{file_name}] at line [{line_number}]: {str(error)}"
    else:
        return f"Error occurred: {str(error)}"


class CustomException(Exception):
    def __init__(self, error: Exception):
        """
        Custom exception that captures file and line details.
        """
        formatted_message = format_error_message(error)
        super().__init__(formatted_message)
        self.error_message = formatted_message

    def __str__(self) -> str:
        return self.error_message
