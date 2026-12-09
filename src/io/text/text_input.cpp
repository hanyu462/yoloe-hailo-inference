#include "io/text/text_input.hpp"

#include <QApplication>
#include <QFormLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QShortcut>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>

#include <algorithm>
#include <cstdlib>
#include <iostream>

namespace yoloe {

namespace {

constexpr int kStopPollMs = 50;
constexpr char kOkStyle[] = "color: #2e9e44;", kErrorStyle[] = "color: #d9363e;", kPendingStyle[] = "color: #c98a00;";

std::string trim(const std::string& s) {
    const auto begin = s.find_first_not_of(" \t");
    if (begin == std::string::npos) return "";
    return s.substr(begin, s.find_last_not_of(" \t") - begin + 1);
}

std::string join(const std::vector<std::string>& names) {
    std::string text;
    for (const std::string& name : names) text += (text.empty() ? "" : ", ") + name;
    return text;
}

bool has_display() {
    return std::getenv("DISPLAY") || std::getenv("WAYLAND_DISPLAY") || std::getenv("QT_QPA_PLATFORM");
}

}  // namespace

bool clean_class_names(const std::vector<std::string>& fields, int max_classes,
                       std::vector<std::string>* names, std::string* error) {
    names->clear();
    for (const std::string& field : fields) {
        const std::string name = trim(field);
        if (!name.empty() && std::find(names->begin(), names->end(), name) == names->end())
            names->push_back(name);
    }
    if (names->empty()) {
        *error = "type at least one class name";
        return false;
    }
    if (static_cast<int>(names->size()) > max_classes) {
        *error = std::to_string(names->size()) + " classes, at most " + std::to_string(max_classes);
        return false;
    }
    return true;
}

TextInput::TextInput() = default;
TextInput::~TextInput() { stop(); }

bool TextInput::start(const TextInputConfig& config) {
    if (running_) return true;
    stop();
    config_ = config;

    std::string error;
    if (!clean_class_names(config_.initial_names, config_.max_classes, &applied_, &error)) {
        std::cerr << "[TextInput] initial class names: " << error << "\n";
        return false;
    }
    // Qt aborts the whole process when it finds no display: check first.
    if (!has_display()) {
        std::cerr << "[TextInput] no display (DISPLAY / WAYLAND_DISPLAY not set): run on the desktop or over `ssh -X`\n";
        return false;
    }
    if (QCoreApplication::instance()) {
        std::cerr << "[TextInput] this process already runs a Qt application\n";
        return false;
    }
    sequence_ = 0;
    ClassNames initial;
    initial.sequence = sequence_;
    initial.names    = applied_;
    class_names.SetData(std::move(initial));

    running_ = true;
    worker_  = std::thread(&TextInput::run, this);
    std::cout << "[TextInput] started with: " << join(applied_) << "\n";
    return true;
}

void TextInput::stop() {
    running_ = false;  // the worker's timer sees it and quits the Qt loop
    if (worker_.joinable())
        worker_.join();
}

std::string TextInput::apply(const std::vector<std::string>& fields, bool* is_error) {
    std::vector<std::string> names;
    std::string error;
    *is_error = !clean_class_names(fields, config_.max_classes, &names, &error);
    if (*is_error) return error;
    if (names == applied_) return "no change";
    applied_ = names;
    ClassNames next;
    next.sequence = ++sequence_;
    next.names    = applied_;
    class_names.SetData(std::move(next));
    std::cout << "[TextInput] applied: " << join(applied_) << "\n";
    return "applied " + std::to_string(applied_.size()) + (applied_.size() == 1 ? " class" : " classes");
}

void TextInput::run() {
    int argc = 1;
    char name[] = "text_input";
    char* argv[] = {name, nullptr};
    QApplication app(argc, argv);

    QWidget window;
    window.setWindowTitle(QString::fromStdString(config_.window_title));
    auto* layout = new QVBoxLayout(&window);
    layout->addWidget(new QLabel("Classes to detect, one per field"));

    auto* form = new QFormLayout();
    std::vector<QLineEdit*> edits;
    for (int i = 0; i < config_.max_classes; ++i) {
        auto* edit = new QLineEdit();
        edit->setMinimumWidth(280);
        edit->setClearButtonEnabled(true);
        form->addRow(QString::number(i), edit);
        edits.push_back(edit);
    }
    layout->addLayout(form);

    auto* status = new QLabel(" ");
    auto* button = new QPushButton("Apply  (Enter)");
    layout->addWidget(status);
    layout->addWidget(button);

    const auto show_applied = [&] {
        for (int i = 0; i < config_.max_classes; ++i)
            edits[i]->setText(i < static_cast<int>(applied_.size()) ? QString::fromStdString(applied_[i]) : QString());
    };
    const auto on_apply = [&] {
        std::vector<std::string> fields;
        for (const QLineEdit* edit : edits) fields.push_back(edit->text().toStdString());
        bool is_error = false;
        const std::string message = apply(fields, &is_error);
        if (!is_error) show_applied();  // trimmed, without gaps and repeats
        status->setStyleSheet(is_error ? kErrorStyle : kOkStyle);
        status->setText(QString::fromStdString(message));
    };
    const auto on_revert = [&] {
        show_applied();
        status->setText(" ");
    };
    for (QLineEdit* edit : edits) {
        QObject::connect(edit, &QLineEdit::returnPressed, &window, on_apply);
        QObject::connect(edit, &QLineEdit::textEdited, &window, [&](const QString&) {
            status->setStyleSheet(kPendingStyle);
            status->setText("not applied yet: press Enter");
        });
    }
    QObject::connect(button, &QPushButton::clicked, &window, on_apply);
    QObject::connect(new QShortcut(QKeySequence(Qt::Key_Escape), &window), &QShortcut::activated, &window, on_revert);

    // stop() is called from another thread: poll its flag from the Qt loop.
    QTimer stop_poll;
    QObject::connect(&stop_poll, &QTimer::timeout, &app, [&] { if (!running_) app.quit(); });
    stop_poll.start(kStopPollMs);

    show_applied();
    window.show();
    app.exec();  // returns on stop() or when the window is closed
    running_ = false;
}

} // namespace yoloe
