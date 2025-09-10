font: str = "Inter"
border_color: str = "#62989F"
border: str = f"1px solid {border_color}"
text_color: str = "#fff"
bg_color: str = "#074650"
# bg_color: str = "#0F181A"
# hover_color: str = "#1E4949" # E1E1E1 light mode
hover_color: str = "#00ACFC" # E1E1E1 light mode
border_radius: str = "15px"
border_hover: str = "1px solid #00f"
border_focus: str = "1px solid #0f0"
margin: int = 20

table_style: str = f"""
    QScrollArea {{ 
        background: transparent; 
        border: {border};
        border-bottom-right-radius: 10px;
        border-bottom-left-radius: 10px;
    }}
    QScrollBar:vertical {{
        border-left: {border};
        border-right: {border};
        background: #0B1313;
        width: 10px;
        margin: 10px 0 10px 0;
    }}
    QScrollBar::handle:vertical {{
        background: #037979;
        min-height: 15px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: #0ff;
        min-height: 15px;
        border-radius: 5px;
    }}

    QScrollBar::sub-line:vertical {{
        border: none;
        background: transparent;
        image: url("img/up-icon.png");
        height: 20px;
        border-radius: 5px;
        width: 20px;
        subcontrol-position: top;
        subcontrol-origin: margin;
    }}
    
    QScrollBar::add-line:vertical {{
        border: none;
        background: transparent;
        image: url("img/down-icon.png");
        height: 20px;
        width: 20px;
        subcontrol-position: bottom;
        subcontrol-origin: margin;
    }}

    QScrollBar::sub-page:vertical,
    QScrollBar::add-page:vertical {{
        background: none;
    }}
    QWidget#item_row {{
        background: transparent;
        border-bottom: {border};
    }}
    QWidget#item_row:hover {{
        background-color: {hover_color};
    }}

    QWidget#central {{
        background: transparent;
    }}

    QLabel#header_l {{
        background: transparent;
        border-top-left-radius: {border_radius};
        border-left: {border};
        border-top: {border};
        padding-left: 15px;
        font-size: 16px;
        font-weight: 600;
        font-family: {font};
        color: {text_color};
    }}
    QLabel#header_r {{
        background: transparent;
        border-top-right-radius: {border_radius};
        border-right: {border};
        border-top: {border};
        border-left: {border};
        font-size: 16px;
        padding-left: 15px;
        font-weight: 600;
        font-family: {font};
        color: {text_color};
    }}
    QLabel#header_id {{
        background: transparent;
        border-top: {border};
        font-size: 16px;
        border-left: {border};
        padding-left: 30px;
        font-weight: 600;
        font-family: {font};
        color: {text_color};
    }}

    QLabel#header {{
        background: transparent;
        border-top: {border};
        font-size: 16px;
        padding-left: 15px;
        font-weight: 600;
        font-family: {font};
        color: {text_color};
        border-left: {border};
    }}

    QLabel#item_l {{
        background: transparent;
        font-size: 16px;
        padding-left: 15px;
        font-weight: 500;
        font-family: {font};
        color: {text_color};
    }}
    
    QLabel#item_r {{
        background: transparent;
        font-size: 16px;
        padding-left: 15px;
        font-weight: 500;
        font-family: {font};
        color: {text_color};
        border-left: {border};
    }}

    QLabel#item_id {{
        background: transparent;
        padding-left: 30px;
        font-size: 16px;
        font-weight: 500;
        font-family: {font};
        color: {text_color};
        border-left: {border};
    }}

    QLabel#item {{
        background: transparent;
        padding-left: 15px;
        font-size: 16px;
        font-weight: 500;
        font-family: {font};
        color: {text_color};
        border-left: {border};
    }}

    QPushButton#item_image {{
        background: transparent;
        font-size: 16px;
        padding: 5px 10px;
        font-family: {font};
        outline: none;
        border: none;
    }}

    QPushButton#item_id_image {{
        background: transparent;
        font-size: 16px;
        padding: 5px 10px;
        font-family: {font};
        border: none;
        outline: none;
    }}
    
    QWidget#btn {{
        background: transparent;
        border-left: {border};
    }}
"""

style: str = f"""
    QMainWindow {{
        background-color: {bg_color};
    }}
    QMenuBar {{
        background: transparent;
    }}
    QMenuBar::item {{
        background: transparent;
        color: {text_color};
        padding: 6px 12px;
        font-family: {font};
        font-weight: 500;
        font-size: 12px;
    }}
    QMenuBar::item:selected {{
        background-color: {hover_color};
        border-radius: 6px;
        margin-top: 2px;
    }}
    QMenu {{
        background-color: {bg_color};
        border: {border};
        padding: 2px;
    }}
    QMenu::item {{
        background-color: #3a3a3a;
        color: {text_color};
        padding: 4px 10px;
        margin: 6px 0;
        border: {border};
        color: {text_color};
        font-family: {font};
        font-weight: 500;
        font-size: 12px;
        border-radius: 8px;
    }}
    QMenu::item:selected {{
        background-color: {hover_color};
        color: {text_color};
        font-family: {font};
        font-weight: 500;
        font-size: 12px;
        border: {border};
    }}
    QMenu::icon {{
        padding-left: 4px;
        padding-right: 4px;
    }}
    
    QWidget#settings_central {{
        background: transparent;
        border: {border};
        border-radius: {border_radius};
    }}
"""

camera_style: str = f"""
    QWidget#center_widget {{
        background: transparent;
        border-radius: {border_radius};
        border: {border};
    }}
    QWidget#camera_widget {{
        background: transparent;
        border-radius: {border_radius};
        border: {border};
    }}
    
    QPushButton#settings {{
        background-color: {bg_color};
        outline: none;
        padding: 4px 2px;
        border-radius: 8px;
        border: none;
    }}
    QPushButton#settings:hover {{
        background-color: {hover_color};
    }}
    QPushButton#settings:disabled {{
        background-color: #f00;
    }}
    QPushButton#start {{
        background-color: {bg_color};
        outline: none;
        padding: 4px 2px;
        border-radius: 8px;
        border: none;
    }}
    QPushButton#start:hover {{
        background-color: {hover_color};
    }}
    QPushButton#start:disabled {{
        background-color: #f00;
    }}
    
    QLabel#aspect {{
        background: transparent;
        font-family: {font};
        font-weight: 500;
        font-size: 16px;
        color: #16FDFD;
        border: {border};
        border-radius: {border_radius};
    }}
    
    QLabel#fps {{
        background: transparent;
        font-family: {font};
        font-weight: 500;
        font-size: 12px;
        margin-right: 20px;
        color: #16FDFD;
    }}
    QLabel#time {{
        background: transparent;
        font-family: {font};
        font-weight: 600;
        font-size: 16px;
        color: #E6ECEE;
    }}
    QLabel#name {{
        background: transparent;
        font-family: {font};
        font-weight: 700;
        font-size: 16px;
        color: #E6ECEE;
    }}
    
    QLabel#count {{
        background-color: #0D5050;
        font-family: {font};
        font-weight: 500;
        margin-left: 20px;
        padding: 5px 20px;
        font-size: 20px;
        border-radius: 8px;
        border: {border};
        color: {text_color};
    }}
    QLabel#number {{
        background-color: #0D5050;
        font-family: {font};
        font-weight: 500;
        margin-left: 20px;
        font-size: 36px;
        padding: 5px 10px;
        border-radius: 8px;
        border: {border};
        color: {text_color};
    }}
    QLabel#id_image {{
        background: transparent;
        margin-right: 15px;
        border-radius: 8px;
        border: {border};
        padding: 0px;
    }}
    QLabel#direction_text {{
        background: transparent;
        font-size: 20px;
        font-weight: 400;
        margin-left: 20px;
        padding-left: 20px;
        border-left: 2px solid {border_color};
        font-family: {font};
        color: {text_color};
    }}
    QLabel#direction {{
        background: transparent;
    }}
"""

side_style: str = f"""
    QScrollArea {{ 
        background: transparent; 
        border: {border};
        border-radius: {border_radius};
    }}
    QScrollBar:vertical {{
        border-left: {border};
        border-right: {border};
        background: transparent;
        width: 10px;
        margin: 10px 0 10px 0;
    }}
    QScrollBar::handle:vertical {{
        background: #037979;
        min-height: 15px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: #0ff;
        min-height: 15px;
        border-radius: 4px;
    }}

    QScrollBar::sub-line:vertical {{
        border: none;
        background: transparent;
        image: url("img/up-icon.png");
        height: 20px;
        border-radius: 5px;
        width: 20px;
        subcontrol-position: top;
        subcontrol-origin: margin;
    }}
    
    QScrollBar::add-line:vertical {{
        border: none;
        background: transparent;
        image: url("img/down-icon.png");
        height: 20px;
        width: 20px;
        subcontrol-position: bottom;
        subcontrol-origin: margin;
    }}

    QScrollBar::sub-page:vertical,
    QScrollBar::add-page:vertical {{
        background: none;
    }}
    
    QScrollBar:horizontal {{
        border-top: {border};
        border-bottom: {border};
        background: transparent;
        height: 10px;
        margin: 0 10px 0 10px;
    }}
    QScrollBar::handle:horizontal {{
        background: #037979;
        min-width: 15px;
        border-radius: 4px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: #0ff;
        min-width: 15px;
        border-radius: 4px;
    }}
    QScrollBar::sub-line:horizontal {{
        border: none;
        background: transparent;
        image: url("img/left-icon.svg");
        height: 20px;
        border-radius: 5px;
        width: 20px;
        subcontrol-position: left;
        subcontrol-origin: margin;
    }}
    QScrollBar::add-line:horizontal {{
        border: none;
        background: transparent;
        image: url("img/right-icon.svg");
        height: 20px;
        width: 20px;
        subcontrol-position: right;
        subcontrol-origin: margin;
    }}

    QScrollBar::sub-page:horizontal,
    QScrollBar::add-page:horizontal {{
        background: none;
    }}
    
    QWidget#side_widget {{
        background: transparent;
        border-radius: {border_radius};
    }}
    QWidget#content {{
        background: transparent;
        border-radius: {border_radius};
    }}
"""

modal_style: str = f"""
    QDialog {{
        background-color: {bg_color};
    }}
    
    QLineEdit#edit {{
        font-family: {font};
        font-weight: 600;
        font-size: 16px;
        color: {text_color};
        background-color: {bg_color};
        border: {border};
        border-radius: 10px;
        padding: 6px 10px;
        margin: 1px {margin}px;
    }}
    QLineEdit#edit:hover {{
        border: {border_hover};
    }}
    QLineEdit#edit:focus {{
        border: {border_focus};
    }}
    QLineEdit#edit:focusout {{
        border: {border};
    }}
    
    QLabel#text0 {{
        background: transparent;
        font-family: {font};
        font-weight: 600;
        font-size: 16px;
        color: {text_color};
        border: none;
        margin: {margin}px;
        margin-bottom: 5px;
    }}
    QLabel#text {{
        background: transparent;
        font-family: {font};
        font-weight: 600;
        font-size: 16px;
        color: {text_color};
        border: none;
        margin: 5px {margin}px;
        padding-top: 10px;
    }}
    
    QPushButton#save_btn {{
        background-color: #007CF0;
        color: {text_color};
        font-family: {font};
        font-weight: 600;
        padding: 10px 25px;
        border-radius: 8px;
        font-size: 16px;
        margin-right: {margin}px;
        margin-top: 20px;
        border: none;
        outline: none;
    }}
    QPushButton#save_btn:hover {{
        background-color: #0B31A5;
    }}
    
    QPushButton#save_btn1 {{
        background-color: #007CF0;
        color: {text_color};
        font-family: {font};
        font-weight: 600;
        padding: 10px 25px;
        border-radius: 8px;
        font-size: 16px;
        margin-right: {margin}px;
        margin-top: 20px;
        margin-bottom: 50px;
        border: none;
        outline: none;
    }}
    
    QPushButton#save_btn1:hover {{
        background-color: #0B31A5;
    }}
"""
